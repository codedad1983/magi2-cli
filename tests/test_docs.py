"""The documentation: every link and picture leads somewhere, every node, example and page is in its list, and every message in troubleshooting.md is still one that the nodes give.
python tests/test_docs.py, without ComfyUI, without torch and without network"""
import re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; DOCS = ROOT / "docs"; HOME = "https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/"; wrong = []
read = lambda p: p.read_text("utf-8")


def slug(title):
    """The anchor that GitHub makes from a title."""
    title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)
    return re.sub(r"[^\w\- ]", "", re.sub(r"[*`]", "", title).strip().lower()).replace(" ", "-")


def anchors(page, known={}):
    if page not in known:
        text, seen, out = re.sub(r"^```.*?^```", "", read(page), flags=re.M | re.S), {}, set()
        for title in re.findall(r"^#{1,6} (.+)$", text, re.M):
            a = slug(title); n = seen[a] = seen.get(a, -1) + 1; out.add(f"{a}-{n}" if n else a)
        known[page] = out | set(re.findall(r'(?:id|name)="([^"]+)"', text))
    return known[page]


# links and pictures
pages, links = [ROOT / "README.md", *DOCS.rglob("*.md"), *(ROOT / "samples").glob("*.md"), *(ROOT / "web/docs").glob("*.md")], 0
for page in pages:
    text = read(page)
    for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text):
        path, _, place = link.partition("#"); ours = re.match(re.escape(HOME) + r"(?:blob|tree|raw)/main/(.*)", path)
        if not ours and re.match(r"[a-z]+:", path): continue
        to = ROOT / ours[1] if ours else (page.parent / path).resolve() if path else page; links += 1
        if not to.exists(): wrong.append(f"{page.relative_to(ROOT)}: {link} leads nowhere")
        elif place and to.suffix == ".md" and place not in anchors(to): wrong.append(f"{page.relative_to(ROOT)}: no title in {to.name} for #{place}")

# lists
settings, everything = read(DOCS / "reference/settings.md"), read(DOCS / "workflows.md")
index = settings.split("**Find a node**")[1].split("**Which setting")[0]; nodes = re.findall(r"^## (.+)$", settings, re.M)
wrong += [f"docs/reference/settings.md: {n} is not under 'Find a node'" for n in nodes if f"(#{slug(n)})" not in index]
examples, about = sorted((ROOT / "workflows").glob("*.json")), sorted((DOCS / "workflows").glob("*.md"))
wrong += [f"docs/workflows.md: {f.name} is missing" for f in [*examples, *about] if f"workflows/{f.name}" not in everything]

# messages: every run of four words of a title must stand in the code. "…" and " / " divide a title into pieces, and a name that the code puts in may break some runs
flat = lambda s: re.sub(r"[\s\"'`\\*]+", " ", s).lower()
code = flat(re.sub(r"[\"'] *\+ *\(?f?[\"']", "", "\n".join(read(f) for f in [*ROOT.glob("*.py"), *(ROOT / "engine").glob("*.py"), *(ROOT / "web").glob("*.js")])))
trouble = read(DOCS / "troubleshooting.md").split("\n## Files")[1]
messages = re.findall(r"^### (.+)$", trouble, re.M) + re.findall(r"^\| (?!Message|---)(.+?) \|", trouble.split("## Nothing to do")[1], re.M)
for message in messages:
    runs = [" ".join(w[i:i + 4]) for piece in re.split(r"…| / ", message) for w in [flat(piece.replace("CHANGED: ", "")).strip(" .:,;()").split()] for i in range(len(w) - 3)]
    if sum(run not in code for run in runs) > max(1, .6 * len(runs)): wrong.append(f"docs/troubleshooting.md: no node says this any more: {message}")

print(f"{len(pages)} pages, {links} links, {len(nodes)} nodes, {len(examples)} examples, {len(messages)} messages")
sys.exit("\n".join(wrong) if wrong else 0)
