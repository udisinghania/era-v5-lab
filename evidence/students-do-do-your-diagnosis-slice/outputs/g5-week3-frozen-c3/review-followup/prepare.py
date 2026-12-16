import difflib
import io
from pathlib import Path
import subprocess
import zipfile

root = Path.cwd()
work = root / "outputs/g5-week3-frozen-c3/review-followup"
repo = Path("D:/github_repos/era-v5-lab")
team = Path("teams/05-architecture")
job_path = team / "jobs/2026-11-15-frozen-c3-muon.md"
patch_path = team / "jobs/evidence/2026-11-15-frozen-c3-muon/c3-original-byte-bpb.patch"
report_path = team / "experiments/results/frozen_tok.md"
train_path = team / "harness/train_week2.py"
test_path = team / "tests/test_week2_scoring.py"
git = ["git", "--git-dir=" + str(repo / ".git")]

def replace_once(content, old, new):
    assert content.count(old) == 1, old
    return content.replace(old, new)

def read_commit(revision, path):
    return subprocess.check_output(
        [*git, "show", f"{revision}:{path.as_posix()}"]
    ).decode("utf-8")

def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")

pinned = work / "pinned"
archive = subprocess.check_output([
    *git, "archive", "--format=zip", "71bc0fb", str(team / "harness").replace("\\", "/"),
    (team / "tests").as_posix(), (team / "configs").as_posix(),
    (team / "experiments/plan_v1.md").as_posix(), "teams/06-performance/configs/base.yaml",
])
with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
    bundle.extractall(pinned)
attached_patch = read_commit("HEAD", patch_path)
original = work / "original.patch"
write(original, attached_patch)
subprocess.run(["git", "apply", str(original)], cwd=pinned, check=True)

train = (pinned / train_path).read_text(encoding="utf-8")
train = replace_once(
    train,
    '    train = DocumentWindows(args.train_data, artifacts, cfg["model"]["block_size"])\n',
    '    data_load_started = time.perf_counter() if artifacts.normalize_c3 else None\n'
    '    train = DocumentWindows(args.train_data, artifacts, cfg["model"]["block_size"])\n',
)
train = replace_once(
    train,
    '    if train.document_hashes & val.document_hashes:\n',
    '    if data_load_started is not None:\n'
    '        data_load_seconds = time.perf_counter() - data_load_started\n'
    '    if train.document_hashes & val.document_hashes:\n',
)
train = replace_once(
    train,
    '    (args.out / "manifest.json").write_text(\n',
    '    if data_load_started is not None:\n'
    '        manifest["data_load_seconds"] = data_load_seconds\n'
    '    (args.out / "manifest.json").write_text(\n',
)
test = read_commit("71bc0fb", test_path)
test = replace_once(test, "from pathlib import Path\n", "from pathlib import Path\nimport os\nfrom types import SimpleNamespace\n")
test = replace_once(
    test,
    "    def test_batched_eval_matches_reference_and_projects_only_scored_tokens(self):\n",
    """    def test_frozen_c3_bpb_uses_original_bytes(self):
        decomposed = "\u09af\u09bc"
        composed = "\u09df"

        def normalize(text):
            return text.replace(decomposed, composed)

        class NormalizingByteFixture(ByteFixture):
            normalize_c3 = True
            tokenizer = SimpleNamespace(normalizer=SimpleNamespace(normalize_str=normalize))

            def encode(self, text):
                return super().encode(normalize(text))

        class BatchedUniformModel(UniformModel):
            def hidden(self, x, valid):
                return x.unsqueeze(-1)

            def head(self, hidden):
                return hidden.new_zeros((len(hidden), 258), dtype=torch.float32)

        document, source = next(
            (document, source)
            for document, source in zip(self.docs, self.rows)
            if source["slice"] == "bn"
        )
        document["text"] = decomposed
        source["text_sha256"] = hashlib.sha256(decomposed.encode("utf-8")).hexdigest()
        self.text.write_text(
            "".join(json.dumps(document) + "\\n" for document in self.docs),
            encoding="utf-8",
        )
        self.save()

        original_bytes = sum(len(doc["text"].encode("utf-8")) for doc in self.docs)
        encoded_bytes = sum(len(normalize(doc["text"]).encode("utf-8")) for doc in self.docs)
        self.assertGreater(original_bytes, encoded_bytes)
        with patch.dict(os.environ):
            os.environ.pop("G5_DOCUMENT_CACHE_DIR", None)
            dataset = DocumentWindows(
                self.text, NormalizingByteFixture(), 7, True, self.sources
            )

        for budget in (None, 24):
            with self.subTest(max_batch_tokens=budget):
                result = evaluate(
                    BatchedUniformModel(), dataset, 1, "cpu", nullcontext,
                    max_batch_tokens=budget,
                )
                self.assertEqual(result["val/utf8_bytes"], original_bytes)
                self.assertEqual(result["val/encoded_utf8_bytes"], encoded_bytes)
                self.assertEqual(result["val/scored_tokens"], encoded_bytes)
                self.assertAlmostEqual(
                    result["val/bpb"], math.log2(258) * encoded_bytes / original_bytes,
                    places=6,
                )
                self.assertEqual(result["val/slices/bn/utf8_bytes"], 6)
                self.assertEqual(result["val/slices/bn/scored_tokens"], 3)
                self.assertAlmostEqual(
                    result["val/slices/bn/bpb"], math.log2(258) / 2, places=6,
                )

    def test_batched_eval_matches_reference_and_projects_only_scored_tokens(self):
""",
)
def diff(path, after):
    before = read_commit("71bc0fb", path)
    return "".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile=f"a/{path.as_posix()}", tofile=f"b/{path.as_posix()}",
    ))

index = attached_patch.index("--- a/teams/05-architecture/harness/week2/artifacts.py\n")
updated_patch = diff(train_path, train) + attached_patch[index:] + diff(test_path, test)
write(work / patch_path, updated_patch)

job = read_commit("HEAD", job_path)
job = replace_once(job, "Pending shivman review", "shivman (lead review on #474)")
job = replace_once(
    job, "step and wall time\n", "step and wall time, data_load_seconds from manifest.json\n",
)
job += (
    "\nAfter applying the C3 patch, run the targeted original-vs-encoded-byte BPB regression from the repository root:\n\n"
    '```bash\npython -m unittest discover -s teams/05-architecture/tests -p test_week2_scoring.py -k test_frozen_c3_bpb_uses_original_bytes -v\n```\n\n'
    "Report `data_load_seconds` from the run manifest. It measures construction of the training and held-out windows together, after file hashing.\n"
)
write(work / job_path, job)

report = read_commit("HEAD", report_path)
report = replace_once(
    report,
    "## Result\n",
    "## Result\n\nFor C3, `train/utf8_bytes` counts encoded training bytes after tokenizer normalization. "
    "`val/utf8_bytes` and per-slice validation byte counts use the original UTF-8 text. "
    "`val/encoded_utf8_bytes` records the normalized holdout byte count separately.\n",
)
report = replace_once(
    report,
    "trainer and runtime identity, and any differences in run settings.\n ",
    "trainer and runtime identity, and any differences in run settings.\n\n"
    "**Frozen run data-load time:** Pending. Copy `data_load_seconds` from the TSAI manifest. "
    "This times construction of the training and held-out windows together, after file hashing.\n",
)
report = replace_once(
    report,
    "A targeted test checked whole-file and per-slice BPB using different original and encoded byte counts.",
    "The attached scoring patch includes a regression for whole-file and per-slice BPB using different original and encoded byte counts. "
    "It exercises both fixed and token-budgeted evaluation batches.",
)
write(work / report_path, report)
print(work)
