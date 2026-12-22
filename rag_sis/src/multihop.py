"""Bounded two-step retrieval, independent of evaluation labels."""
import re
from itertools import zip_longest

from src.generate import grounded_answer


JOIN = re.compile(
    r"(?:\s*,?\s+\b(?:and|и|а)\s+|[?;]\s+)(?=(?:where|why|what|which|how|when|who|"
    r"кто|где|зачем|почему|когда|откуда|как\w*|сколько|чем|что)\b)", re.I)
REFERENCE = re.compile(r"\b(it|its|this|that|their|they|его|её|ее|их|этот|эта|он|она|него|неё)\b", re.I)


def decompose(question):
    """Return (query, document scope) pairs. Empty means ordinary single retrieval."""
    ru = bool(re.search("[а-яё]", question, re.I))
    lecture = re.search(r"(?:lecture|лекци[яиюе])\s*[#№]?\s*(\d+)\b", question, re.I)
    calendar = re.search(r"syllabus|calendar|силлабус|календар", question, re.I)
    compare = re.search(r"\b(compare|same|differ\w*|match\w*|сравн\w*|совпада\w*|отлич\w*)\b", question, re.I)
    if lecture and calendar and compare:
        n = lecture[1]
        if ru:
            return [(f"Какая тема лекции №{n} в календаре силлабуса?", "syllabus"),
                    (f"Как называется лекция №{n} на титульном слайде?", "lecture")]
        return [(f"What is the topic of Lecture #{n} in the syllabus course calendar?", "syllabus"),
                (f"What is the title of Lecture {n} on the first slide of the lecture file?", "lecture")]
    parts = JOIN.split(question.strip().rstrip("?"), maxsplit=1)
    if len(parts) != 2 or not all(s.strip() for s in parts):
        return []
    return [(part.strip() + "?", "any") for part in parts]


def interleave(groups):
    """Deduplicate by chunk ID while retaining the rank of each hop's best hit."""
    unique = {}
    for row in zip_longest(*groups):
        for doc in row:
            if doc:
                unique.setdefault(doc["id"], doc)
    return list(unique.values())


def week_row(query, docs):
    """Extract a unique task from a week-first table; never splice OCR lines."""
    if not re.search(r"pattern|task|assignment|паттерн|задани|шаблон", query, re.I) or re.search(
            r"points|weight|score|worth|балл|процент|вес", query, re.I):
        return None
    match = re.search(r"(?:\bweek\s*#?\s*(\d+)|\b(\d+)(?:-й|[аяую]*)?\s+недел\w*)", query, re.I)
    if not match:
        return None
    number = match[1] or match[2]
    matches = {}
    for i, doc in enumerate(docs, 1):
        header = None
        for line in doc["text"].splitlines():
            if re.match(r"^\s*(week|неделя)\s*\|", line, re.I):
                header = line.split("|")[1].strip().casefold() in {"tsis", "task", "assignment", "задание"}
            elif "|" not in line:
                header = None
            elif header and re.match(rf"^\s*{number}\s*\|", line):
                task = line.split("|")[1].strip()
                if task:
                    matches.setdefault((doc["course"], task), dict(
                        answer=task, quote=line.strip(), id=i,
                        citation=f"[{doc['course']}/{doc['file']}, p. {doc['page']}]"))
    return next(iter(matches.values())) if len(matches) == 1 else None


def answer_parts(cfg, retriever, question, plan, course, k, method):
    groups, steps, facts = [], [], []
    ru = bool(re.search("[а-яё]", question, re.I))
    if not course:
        named = [c for c in retriever.courses() if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", question, re.I)]
        if len(named) == 1:
            course = named[0]
    for query, scope in plan:
        title = None
        if steps and REFERENCE.search(query):
            if not facts:
                break
            context = " ".join(f["answer"] for f in facts)
            title = re.fullmatch(r"Assignment\s+\d+[.:]?\s+(.+?)\s+implementation", context, re.I)
            if title:
                scope = "lecture"
                if ru:
                    query = f"Для паттерна {title[1]}: {query}"
                else:
                    query = f"In the {title[1]} pattern, " + re.sub(r"\bits\b", "the", query, flags=re.I)
            else:
                query = ("Контекст: " if ru else "Context: ") + context + "\n" + query
        docs = retriever.search(query, k=k, course=course, method=method, scope=scope)
        # Match a named pattern to its own definition before considering examples.
        definition = None
        if title:
            for doc in docs:
                match = re.search(r"(?ms)^Intent\s*\n(.+?)\nMotivation\b", doc["text"])
                if match and title[1].casefold() in doc["text"][:match.start()].casefold():
                    docs = [doc] + [item for item in docs if item["id"] != doc["id"]]
                    definition = dict(doc, text=match[1])
                    break
        groups.append(docs)
        task = week_row(query, docs) if not steps else None
        if task:
            evidence, status = [task], "cited"
        elif definition:
            _, evidence, status = grounded_answer(cfg, query, [definition])
            if not evidence:
                _, evidence, status = grounded_answer(cfg, query, docs)
        else:
            _, evidence, status = grounded_answer(cfg, query, docs)
        steps.append(dict(query=query, scope=scope, status=status, hits=len(docs)))
        for fact in evidence:
            facts.append(dict(fact, chunk=docs[fact["id"] - 1]["id"], scope=scope))
    sources = interleave(groups)
    positions = {s["id"]: i for i, s in enumerate(sources, 1)}
    for fact in facts:
        fact["id"] = positions[fact.pop("chunk")]
    complete = len(steps) == len(plan) and all(step["status"] == "cited" for step in steps)
    labels = {"syllabus": "Силлабус" if ru else "Syllabus", "lecture": "Лекция" if ru else "Lecture"}
    lines = []
    for fact in facts:
        label = labels.get(fact["scope"])
        prefix = f"**{label}** — " if label else ""
        lines.append(f"{prefix}{fact['answer']} {fact['citation']}")
    if complete and plan[0][1] == "syllabus":
        titles = {re.sub(r"^(lecture|лекция)\s*[#№]?\s*\d+\W*", "", f["answer"].casefold()).strip(" .")
                  for f in facts}
        if len(titles) > 1:
            lines.insert(0, "Названия тем различаются." if ru else "The topic titles differ.")
    if not complete:
        lines.append("Не удалось подтвердить все части ответа." if ru else
                     "I could not verify all parts of the answer.")
    status = "cited" if complete else ("partial" if facts else "no_answer")
    return "\n\n".join(lines), facts, status, sources, steps
