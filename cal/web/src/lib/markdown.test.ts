import { describe, expect, it } from "vitest";
import { inline, parseMarkdown } from "./markdown";

describe("markdown", () => {
  it("reads headings, paragraphs, lists, tables and code", () => {
    const b = parseMarkdown("# Design d1\n\nSome **bold** and `code`.\nSame paragraph.\n\n- one\n- two\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n```\nx = 1\n```\n");
    expect(b.map((x) => x.t)).toEqual(["h", "p", "ul", "table", "pre"]);
    expect(b[1]).toEqual({ t: "p", text: [{ t: "text", v: "Some " }, { t: "b", v: "bold" }, { t: "text", v: " and " }, { t: "code", v: "code" }, { t: "text", v: ". Same paragraph." }] });
    expect(b[3]).toMatchObject({ t: "table", rows: [[[{ v: "1" }], [{ v: "2" }]]] });
    expect(b[4]).toEqual({ t: "pre", text: "x = 1" });
  });

  it("reads images", () => {
    expect(inline("![seat](report/seat.png)")).toEqual([{ t: "img", alt: "seat", src: "report/seat.png" }]);
  });
});
