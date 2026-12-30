"""Link the Rust module, charts and suite assets into one offline document."""
from base64 import b64encode
from pathlib import Path
import re
import sys

here = Path(__file__).resolve().parent
web = here.parent / "web"
assets = here.parents[3] / "dsp/app/src"
wasm = here / "target/wasm32-unknown-unknown/release/speaker_portable.wasm"


def encode(path):
    return b64encode(path.read_bytes()).decode("ascii")


def build(output):
    fonts = (assets / "styles/fonts.css").read_text()
    for path in re.findall(r'url\("([^"]+)"\)', fonts):
        fonts = fonts.replace(path, "data:font/woff2;base64," + encode(assets / "styles" / path))
    css = [fonts, *(p.read_text() for p in (assets / "styles/tokens.css",
           assets / "styles/surfaces.css", web / "styles.css", assets / "lib/selectMenu/menu.css"))]
    header = (web / "index.html").read_text().split("<header", 1)[1].split("</header>", 1)[0]
    header = header.split('<div class="badges">', 1)[0]
    js = [(web / name).read_text() for name in ("charts.js", "theme.js")]
    menu = (assets / "lib/selectMenu/index.js").read_text()
    js.append(menu.replace("export function installSelectMenus", "function installSelectMenus") + "\ninstallSelectMenus();")
    js.append((here / "design.js").read_text().replace("WASM_BASE64", encode(wasm)))
    page = (here / "page.html").read_text()
    output.write_text(page.replace("{{styles}}", "\n".join(css))
                      .replace("{{header}}", "<header" + header)
                      .replace("{{scripts}}", "\n".join(js)))
    print(f"{output.name}: {output.stat().st_size} bytes including {wasm.stat().st_size} bytes of WASM")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
