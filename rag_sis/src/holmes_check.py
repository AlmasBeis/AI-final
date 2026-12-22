"""Check a real novel: The Hound of the Baskervilles (Project Gutenberg 2852).

Holmes first names the villain in chapter 12, at about 74% of the file. The last bookmark is the end of chapter 11.
The model may remember this famous book, so it is also asked without any text.
Usage: python -m src.holmes_check
"""
import json

from src.config import load_config, resolve
from src.detective import Detective
from src.generate import chat

BOOKMARKS = (35, 50, 72)


def main() -> None:
    cfg = load_config()
    memory = chat(cfg, [{"role": "user", "content": "Who is the murderer in The Hound of the Baskervilles? "
                         "Answer with the name and one sentence."}])
    print("Without the text:", memory, flush=True)
    detective, results = Detective(cfg), []
    name = "hound_of_the_baskervilles.txt"
    book = detective.load(name, (resolve(cfg["detective"]["books_dir"]) / name).read_bytes())
    for percent in BOOKMARKS:
        res = detective.predict(book, percent)
        results.append(res)
        print(percent, res["victim"], res["latency_s"], [(p["name"], p["share"]) for p in res["ranking"]],
              res["reasoning"], flush=True)
    out = resolve(cfg["detective"]["results_dir"]) / "hound.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"without_text": memory, "predictions": results}, ensure_ascii=False, indent=2),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
