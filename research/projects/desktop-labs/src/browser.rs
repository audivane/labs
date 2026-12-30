use super::{alert, Lab, ROOMCAL, SPEAKER};
use gtk::{gio, glib, prelude::*, ApplicationWindow};
use std::{fs, path::Path};
use webkit2gtk::{
    DownloadExt, NavigationPolicyDecision, NavigationPolicyDecisionExt, PolicyDecisionExt,
    PolicyDecisionType, SettingsExt, URIRequestExt, UserContentInjectedFrames, UserContentManager,
    UserContentManagerExt, UserScript, UserScriptInjectionTime, WebContext, WebContextExt, WebView,
    WebViewExt,
};

// The sidecar supplies the ephemeral port and, for Roomcal, a fresh key.
// Never send this URL to another process or include it in diagnostics.
pub(super) fn ready(lab: Lab, url: &str) -> Option<(&str, &str)> {
    let (port, path) = url.strip_prefix("http://127.0.0.1:")?.split_once('/')?;
    let n = port.parse::<u16>().ok()?;
    if n == 0 || (8080..=8091).contains(&n) || n.to_string() != port {
        return None;
    }
    if lab.tool == "roomcal" {
        let key = path.strip_prefix("?k=")?;
        if key.len() != 32 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
    } else if !path.is_empty() {
        return None;
    }
    Some((url, &url[..url.len() - path.len()]))
}

// origin includes the trailing slash to delimit the authority.
fn allowed(origin: &str, uri: &str) -> bool {
    uri.strip_prefix("blob:").unwrap_or(uri).starts_with(origin)
}

fn skin(value: &str) -> bool {
    matches!(value, "light" | "dark" | "system")
}

fn preferences(lab: Lab, origin: &str) -> UserContentManager {
    let manager = UserContentManager::new();
    let dir = glib::user_config_dir().join("audivane");
    let file = dir.join(format!("{}-skin", lab.tool));
    let saved = fs::read_to_string(&file).unwrap_or_default();
    let initial = if skin(&saved) { saved.as_str() } else { "dark" };
    let script = format!(
        r#"
        (() => {{
            if (location.origin + '/' !== '{origin}') return;
            const key = '{}';
            try {{
                if (!localStorage.getItem(key)) localStorage.setItem(key, '{initial}');
            }} catch {{}}
            window.addEventListener('change', e => {{
                if (e.target.matches('select.rc-skin, select#skin'))
                    window.webkit.messageHandlers.skin.postMessage(e.target.value);
            }}, true);
        }})();
    "#,
        lab.skin
    );
    manager.add_script(&UserScript::new(
        &script,
        UserContentInjectedFrames::TopFrame,
        UserScriptInjectionTime::Start,
        &[],
        &[],
    ));
    manager.connect_script_message_received(Some("skin"), move |_, result| {
        if let Some(value) = result.js_value() {
            let value = value.to_string();
            if skin(&value) && fs::create_dir_all(&dir).is_ok() {
                let _ = glib::file_set_contents(&file, value.as_bytes());
            }
        }
    });
    manager.register_script_message_handler("skin");
    manager
}

// Keep the window manager's ordinary title bar. The companion picker lives in
// the existing app header, inside an isolated script world. Neither the page
// nor a message can supply an executable path or arguments.
fn companions(manager: &UserContentManager, window: &ApplicationWindow, lab: Lab, origin: &str) {
    const WORLD: &str = "audivane.companions";
    let apps: Vec<_> = [
        (ROOMCAL.name, ROOMCAL.exe),
        (SPEAKER.name, SPEAKER.exe),
        ("DSP", "audivane-dsp-ui"),
    ]
    .into_iter()
    .filter(|(_, exe)| *exe != lab.exe)
    .filter_map(|(name, exe)| glib::find_program_in_path(exe).map(|path| (name, path)))
    .collect();
    if apps.is_empty() {
        return;
    }

    let names: Vec<_> = apps.iter().map(|(name, _)| *name).collect();
    let script = include_str!("companions.js")
        .replace("__ORIGIN__", origin)
        .replace("__APPS__", &names.join("|"));
    let parent = window.downgrade();
    manager.connect_script_message_received(Some("companion"), move |_, result| {
        let Some(window) = parent.upgrade() else {
            return;
        };
        let Some(value) = result.js_value() else {
            return;
        };
        let name = value.to_string();
        let Some((_, path)) = apps.iter().find(|(n, _)| *n == name) else {
            return;
        };
        let launcher = gio::SubprocessLauncher::new(gio::SubprocessFlags::NONE);
        for var in ["G_APPLICATION_SERVICE", "DESKTOP_STARTUP_ID", "SPEAKER_AMP"] {
            launcher.unsetenv(var);
        }
        if launcher.spawn(&[path.as_os_str()]).is_err() {
            alert(
                &window,
                "Cannot open the application. Check that it is installed.",
            );
        }
    });
    if manager.register_script_message_handler_in_world("companion", WORLD) {
        manager.add_script(&UserScript::for_world(
            &script,
            UserContentInjectedFrames::TopFrame,
            UserScriptInjectionTime::End,
            WORLD,
            &[],
            &[],
        ));
    }
}

fn downloads(context: &WebContext, window: &ApplicationWindow, origin: &str) {
    let window = window.downgrade();
    let origin = origin.to_owned();
    context.connect_download_started(move |_, download| {
        let uri = download.request().and_then(|r| r.uri());
        if !uri.is_some_and(|uri| allowed(&origin, &uri)) {
            download.cancel();
            return;
        }
        let window = window.clone();
        download.connect_decide_destination(move |download, suggested| {
            let Some(parent) = window.upgrade() else {
                download.cancel();
                return true;
            };
            let dialog = gtk::FileChooserNative::new(
                Some("Save a copy"),
                Some(&parent),
                gtk::FileChooserAction::Save,
                Some("Save"),
                Some("Cancel"),
            );
            dialog.set_do_overwrite_confirmation(true);
            let name = Path::new(suggested).file_name().and_then(|s| s.to_str());
            dialog.set_current_name(name.unwrap_or("Audivane"));
            let destination = (dialog.run() == gtk::ResponseType::Accept)
                .then(|| dialog.uri())
                .flatten();
            dialog.destroy();
            if let Some(uri) = destination {
                download.set_allow_overwrite(true);
                download.set_destination(&uri);
            } else {
                download.cancel();
            }
            true
        });
    });
}

pub(super) fn view(lab: Lab, window: &ApplicationWindow, origin: &str) -> WebView {
    let context = WebContext::new_ephemeral();
    downloads(&context, window, origin);
    let manager = preferences(lab, origin);
    companions(&manager, window, lab, origin);
    let view = WebView::builder()
        .web_context(&context)
        .user_content_manager(&manager)
        .build();
    if let Some(settings) = WebViewExt::settings(&view) {
        settings.set_enable_webaudio(true);
    }
    let origin = origin.to_owned();
    view.connect_decide_policy(move |_, decision, kind| {
        if matches!(
            kind,
            PolicyDecisionType::NavigationAction | PolicyDecisionType::NewWindowAction
        ) {
            let uri = decision
                .downcast_ref::<NavigationPolicyDecision>()
                .and_then(|d| d.navigation_action())
                .and_then(|a| a.request())
                .and_then(|r| r.uri());
            if !uri.is_some_and(|uri| allowed(&origin, &uri)) {
                decision.ignore();
                return true;
            }
        }
        false
    });
    view
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readiness_accepts_only_the_expected_lab_endpoint() {
        let root = "http://127.0.0.1:35444/";
        let room = "http://127.0.0.1:35444/?k=ae1278998778412bbefcd00012345ade";
        assert_eq!(ready(SPEAKER, root), Some((root, root)));
        assert_eq!(ready(ROOMCAL, room), Some((room, root)));
        assert_eq!(ready(SPEAKER, room), None);
        assert_eq!(ready(ROOMCAL, root), None);
        for invalid in [
            "http://127.0.0.1:0/",
            "http://127.0.0.1:8083/",
            "http://127.0.0.1:65536/",
            "http://127.0.0.1:035444/",
            "http://127.0.0.1:35444@remote/",
            "http://localhost:35444/",
            "http://127.0.0.1:35444/index.html",
            "http://127.0.0.1:35444/?k=ae1278998778412bbefcd00012345ad!",
            "http://127.0.0.1:35444/?k=ae1278998778412bbefcd00012345ade&x=y",
        ] {
            assert_eq!(ready(SPEAKER, invalid), None);
            assert_eq!(ready(ROOMCAL, invalid), None);
        }
    }

    #[test]
    fn navigation_and_downloads_stay_on_the_active_origin() {
        let origin = "http://127.0.0.1:4321/";
        assert!(allowed(origin, "http://127.0.0.1:4321/path"));
        assert!(allowed(origin, "blob:http://127.0.0.1:4321/export"));
        for invalid in [
            "http://127.0.0.1:43210/",
            "http://127.0.0.1:4321@remote/",
            "blob:http://127.0.0.1:43210/export",
            "http://localhost:4321/",
            "data:text/plain,abc",
            "file:///tmp/export",
            "javascript:void(0)",
        ] {
            assert!(!allowed(origin, invalid));
        }
    }

    #[test]
    fn preferences_accept_only_known_values() {
        for valid in ["light", "dark", "system"] {
            assert!(skin(valid));
        }
        for invalid in ["", "Dark", "dark\n", "light'; alert(1); //"] {
            assert!(!skin(invalid));
        }
    }
}
