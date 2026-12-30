mod browser;

use gtk::{gio, glib, prelude::*, ApplicationWindow};
use std::{cell::Cell, env, ffi::OsStr, path::Path, rc::Rc, time::Duration};
use webkit2gtk::WebViewExt;

#[derive(Clone, Copy)]
struct Lab {
    exe: &'static str,
    id: &'static str,
    name: &'static str,
    tool: &'static str,
    skin: &'static str,
}

const ROOMCAL: Lab = Lab {
    exe: "audivane-roomcal",
    id: "app.audivane.Roomcal",
    name: "Roomcal",
    tool: "roomcal",
    skin: "roomcal-skin",
};
const SPEAKER: Lab = Lab {
    exe: "audivane-speaker-lab",
    id: "app.audivane.SpeakerLab",
    name: "Speaker Lab",
    tool: "speaker",
    skin: "audivane-lab-skin",
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Engine {
    Idle,
    Running,
    Reopen,
}

fn main() -> glib::ExitCode {
    let argv0 = env::args_os().next().unwrap_or_default();
    let Some(lab) = [ROOMCAL, SPEAKER]
        .into_iter()
        .find(|lab| Path::new(&argv0).file_name() == Some(OsStr::new(lab.exe)))
    else {
        return glib::ExitCode::FAILURE;
    };
    glib::set_prgname(Some(lab.exe));
    glib::set_application_name(&format!("Audivane {}", lab.name));
    let app = gtk::Application::new(Some(lab.id), Default::default());
    app.connect_startup(move |_| {
        // GTK 3 uses the program name for xdg_toplevel.app_id. Keep the
        // executable name on X11 to match StartupWMClass.
        if gtk::gdk::Display::default().is_some_and(|d| d.type_().name() == "GdkWaylandDisplay") {
            glib::set_prgname(Some(lab.id));
        }
    });
    let state = Rc::new(Cell::new(Engine::Idle));
    for signal in [libc::SIGINT, libc::SIGTERM] {
        let app = app.downgrade();
        let state = Rc::clone(&state);
        glib::unix_signal_add_local(signal, move || {
            if state.get() == Engine::Reopen {
                state.set(Engine::Running);
            }
            // A modal dialog runs a nested GTK loop and can hold the
            // input grab. Dismiss it before requesting window shutdown.
            for widget in gtk::Window::list_toplevels() {
                if let Some(dialog) = widget.downcast_ref::<gtk::Dialog>() {
                    dialog.response(gtk::ResponseType::Cancel);
                }
            }
            if let Some(app) = app.upgrade() {
                for window in app.windows() {
                    window.close();
                }
            }
            glib::ControlFlow::Continue
        });
    }
    app.connect_activate(move |app| {
        if let Some(window) = app.active_window() {
            window.present();
        } else if state.get() == Engine::Idle {
            activate(app, lab, Rc::clone(&state));
        } else {
            // GTK has destroyed the window but the previous engine is
            // still cleaning up. Coalesce any launches during that interval.
            state.set(Engine::Reopen);
        }
    });
    app.run_with_args(&[lab.exe])
}

fn alert(window: &ApplicationWindow, message: &str) {
    let dialog = gtk::MessageDialog::new(
        Some(window),
        gtk::DialogFlags::MODAL | gtk::DialogFlags::DESTROY_WITH_PARENT,
        gtk::MessageType::Error,
        gtk::ButtonsType::Close,
        message,
    );
    dialog.run();
    dialog.close();
}

// Keep stdin open while the window lives. A normal close and a shell crash
// both deliver EOF to the engine so Roomcal can stop any active measurement.
struct Session {
    window: ApplicationWindow,
    input: gio::OutputStream,
    child: gio::Subprocess,
    deadline: Cell<Option<glib::SourceId>>,
}

impl Session {
    fn cancel_deadline(&self) {
        if let Some(timer) = self.deadline.take() {
            timer.remove();
        }
    }

    fn stop(self: &Rc<Self>) {
        if self.input.is_closed() {
            return;
        }
        self.cancel_deadline();
        let _ = self.input.close(gio::Cancellable::NONE);
        // Roomcal stops playback, probes, and jobs before returning. Leave
        // ample time for all cleanup, then bound a wedged engine by handle.
        let engine = Rc::clone(self);
        let deadline = glib::timeout_add_local_once(Duration::from_secs(60), move || {
            engine.deadline.take();
            engine.child.force_exit();
        });
        self.deadline.set(Some(deadline));
    }

    fn fail(self: &Rc<Self>, message: &str) {
        if !self.input.is_closed() {
            self.stop();
            alert(&self.window, message);
            self.window.close();
        }
    }
}

fn spawn(lab: Lab) -> Option<gio::Subprocess> {
    let script = env::current_exe().ok()?.with_file_name("sidecar.py");
    let runtime = script.with_file_name("runtime");
    let python = if runtime.exists() {
        runtime.join("bin/python3")
    } else {
        "/usr/bin/python3".into()
    };
    let launcher = gio::SubprocessLauncher::new(
        gio::SubprocessFlags::STDIN_PIPE | gio::SubprocessFlags::STDOUT_PIPE,
    );
    // The lab also starts measurement/design children with sys.executable.
    for key in ["PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"] {
        launcher.unsetenv(key);
    }
    launcher.setenv("PYTHONNOUSERSITE", "1", true);
    launcher.setenv("PYTHONSAFEPATH", "1", true);
    launcher.setenv("PYTHONDONTWRITEBYTECODE", "1", true);
    launcher
        .spawn(&[
            python.as_os_str(),
            OsStr::new("-I"),
            OsStr::new("-B"),
            script.as_os_str(),
            OsStr::new(lab.tool),
        ])
        .ok()
}

fn activate(app: &gtk::Application, lab: Lab, state: Rc<Cell<Engine>>) {
    let window = ApplicationWindow::new(app);
    window.set_title(&format!("Audivane {}", lab.name));
    window.set_default_size(1260, 820);
    window.set_icon_name(Some(lab.exe));
    let spinner = gtk::Spinner::new();
    spinner.set_size_request(36, 36);
    spinner.set_halign(gtk::Align::Center);
    spinner.set_valign(gtk::Align::Center);
    spinner.start();
    window.add(&spinner);
    window.show_all();

    let Some(child) = spawn(lab) else {
        alert(&window, "Cannot start the lab. Check the installation.");
        window.close();
        return;
    };
    let input = child.stdin_pipe().expect("requested stdin pipe");
    let output = child.stdout_pipe().expect("requested stdout pipe");
    state.set(Engine::Running);
    let session = Rc::new(Session {
        window,
        input,
        child,
        deadline: Cell::new(None),
    });
    let engine = Rc::clone(&session);
    session.window.connect_destroy(move |_| engine.stop());

    // Keep the single-instance registration until the engine has actually
    // stopped. Shutdown can take several seconds and must never block GTK.
    let hold = app.hold();
    let app = app.clone();
    let engine = Rc::clone(&session);
    session.child.wait_async(gio::Cancellable::NONE, move |_| {
        engine.fail("The lab engine stopped. Check the installation and your saved sessions.");
        engine.cancel_deadline();
        if state.replace(Engine::Idle) == Engine::Reopen {
            app.activate();
        }
        drop(hold);
    });

    let engine = Rc::clone(&session);
    let deadline = glib::timeout_add_local_once(Duration::from_secs(45), move || {
        engine.deadline.take();
        engine.fail("The lab engine did not start in time.");
    });
    session.deadline.set(Some(deadline));
    gio::DataInputStream::new(&output).read_line_async(
        glib::Priority::DEFAULT,
        gio::Cancellable::NONE,
        move |line| {
            if session.input.is_closed() {
                return;
            }
            session.cancel_deadline();
            let url = line.ok().and_then(|bytes| String::from_utf8(bytes).ok());
            let Some((url, origin)) = url.as_deref().and_then(|u| browser::ready(lab, u)) else {
                session
                    .fail("Cannot start the lab. Check the installation and your saved sessions.");
                return;
            };
            let view = browser::view(lab, &session.window, origin);
            let engine = Rc::clone(&session);
            view.connect_web_process_terminated(move |_, _| {
                engine.fail("The web view stopped. Reopen the lab to resume.");
            });
            session.window.remove(&spinner);
            session.window.add(&view);
            view.show();
            view.load_uri(url);
        },
    );
}
