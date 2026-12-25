"""Build a Freebase id -> English name table for the entities the LLM baselines see.

    python scripts/fetch_names.py --webqsp webqsp_raw/WebQSP/data \
        --context results/llm_baselines/system_full.jsonl results/llm_baselines/system_half.jsonl \
        --out artifacts/names.json

Names come first from the WebQSP release (Yih et al., 2016), which names every topic entity and
answer, then from Wikidata, whose items carry their Freebase id (property P646), for the other
entities in the context files. Entities without a name in either (Freebase's compound value nodes,
mostly) stay out of the table. Queries go to the public Wikidata SPARQL service in batches, one at a
time with a pause between them; the table is saved after every batch, so a stopped run resumes.
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ENDPOINT = "https://query.wikidata.org/sparql"
QUERY = """SELECT ?fb ?label WHERE {
  VALUES ?fb { %s }
  ?item wdt:P646 ?fb .
  ?item rdfs:label ?label .
  FILTER(LANG(?label) = "en")
}"""


def webqsp_names(folder):
    names = {}
    for split in ("train", "test"):
        for q in json.loads((folder / f"WebQSP.{split}.json").read_text(encoding="utf-8"))["Questions"]:
            for parse in q["Parses"]:
                if parse.get("TopicEntityMid") and parse.get("TopicEntityName"):
                    names[parse["TopicEntityMid"]] = parse["TopicEntityName"]
                for a in parse["Answers"]:
                    if a["AnswerType"] == "Entity" and a.get("EntityName"):
                        names[a["AnswerArgument"]] = a["EntityName"]
    return names


def query(mids, retries=4):
    values = " ".join('"/' + m.replace(".", "/") + '"' for m in mids)
    data = urllib.parse.urlencode({"query": QUERY % values, "format": "json"}).encode()
    request = urllib.request.Request(ENDPOINT, data=data, headers={
        "User-Agent": "kgqa-research-names/1.0 (academic project; batch lookup of Freebase ids)",
        "Accept": "application/sparql-results+json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                rows = json.load(response)["results"]["bindings"]
            return {r["fb"]["value"][1:].replace("/", "."): r["label"]["value"] for r in rows}
        except Exception as error:  # rate limits and timeouts: wait and try again
            wait = 10 * (attempt + 1)
            print(f"  {type(error).__name__}: {error}; retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit("Wikidata did not answer; run again later to resume")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--webqsp", type=Path, required=True, help="the data folder of the WebQSP release")
    p.add_argument("--context", type=Path, nargs="+", required=True, help="files from evaluate_reranker.py --predictions")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=200)
    p.add_argument("--pause", type=float, default=1.0)
    args = p.parse_args()

    names = json.loads(args.out.read_text()) if args.out.exists() else {}
    names.update(webqsp_names(args.webqsp))
    wanted = set()
    for path in args.context:
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            wanted.update(row["answers"])
            for _, found, _ in row["context"]:
                wanted.update(found)
    asked = set(names.pop("__asked__", []))
    todo = sorted(m for m in wanted if m.startswith(("m.", "g.")) and m not in names and m not in asked)
    print(f"{len(names)} names known, {len(todo)} ids to look up", flush=True)
    for i in range(0, len(todo), args.batch):
        batch = todo[i:i + args.batch]
        names.update(query(batch))
        asked.update(batch)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**names, "__asked__": sorted(asked)}))
        if (i // args.batch) % 20 == 0:
            print(f"  {i + len(batch)}/{len(todo)} looked up, {len(names)} names", flush=True)
        time.sleep(args.pause)
    named = sum(m in names for m in wanted)
    print(f"done: {named} of {len(wanted)} context entities have a name", flush=True)
    args.out.write_text(json.dumps({**names, "__asked__": sorted(asked)}))


if __name__ == "__main__":
    main()
