# Generates notebooks/DocuMind_Kaggle_Execution.ipynb. The notebook runs the real project modules
# (pytest, ingest.build, ingest.inspect_pdf, eval.run_eval, uvicorn) from the uploaded source archive.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

$cells = @()
function Add-Md([string]$text) { $script:cells += @{ cell_type = 'markdown'; metadata = @{}; source = $text } }
function Add-Code([string]$text) { $script:cells += @{ cell_type = 'code'; metadata = @{}; execution_count = $null; outputs = @(); source = $text } }

Add-Md @'
# DocuMind AI: Kaggle execution

Runs the project on Kaggle CPU: dependency install, tests, PDF ingestion (extraction, curated-data verification, FAISS index), API smoke test and evaluation.
Inputs are **private** Kaggle datasets: the source archive and the reference PDF. The Gemini key is read from the Kaggle secret `GEMINI_API_KEY` and is never printed.
Every step records its exit code in `outputs/run_summary.json`.
'@

Add-Code @'
import json, os, subprocess, sys, time, glob, shutil, zipfile
from pathlib import Path
OUT = Path("/kaggle/working/outputs"); OUT.mkdir(parents=True, exist_ok=True)
SUMMARY = {"steps": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
def step(name, cmd, cwd=None, env=None, timeout=3600):
    t = time.time()
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    log = OUT / f"{name}.log"
    log.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    SUMMARY["steps"][name] = {"exit_code": proc.returncode, "seconds": round(time.time() - t, 1)}
    (OUT / "run_summary.json").write_text(json.dumps(SUMMARY, indent=2))
    tail = (proc.stdout + proc.stderr)[-6000:]
    print(f"== {name}: exit {proc.returncode} in {time.time()-t:.0f}s ==\n{tail}")
    return proc.returncode
step("pip_install", [sys.executable, "-m", "pip", "install", "-q", "pymupdf", "faiss-cpu", "sentence-transformers", "rank_bm25", "google-genai", "fastapi", "uvicorn", "httpx", "pytest"])
step("pip_freeze", [sys.executable, "-m", "pip", "freeze"])
'@

Add-Code @'
# Locate the private inputs and assemble the working copy of the project.
WORK = Path("/tmp/DocuMind_AI")  # outside /kaggle/working so the PDF is never saved as a notebook output
if WORK.exists():
    shutil.rmtree(WORK)
zips = glob.glob("/kaggle/input/**/documind_source*.zip", recursive=True)
mains = glob.glob("/kaggle/input/**/app/main.py", recursive=True)
if zips:
    with zipfile.ZipFile(zips[0]) as zf:
        zf.extractall(WORK)
elif mains:
    shutil.copytree(Path(mains[0]).parents[1], WORK)
else:
    raise FileNotFoundError("source archive not found under /kaggle/input")
pdfs = [p for p in glob.glob("/kaggle/input/**/*.pdf", recursive=True) if Path(p).name == "Machine_Learning_Essentials.pdf"]
assert pdfs, "reference PDF not found under /kaggle/input"
(WORK / "data").mkdir(exist_ok=True)
shutil.copy(pdfs[0], WORK / "data" / "Machine_Learning_Essentials.pdf")
print("source:", zips[:1] or mains[:1], "pdf:", pdfs[0])
print(sorted(p.name for p in WORK.iterdir()))
'@

Add-Code @'
# Gemini key from Kaggle Secrets (never printed). Then list available models and pick the configured one.
key = None
try:
    from kaggle_secrets import UserSecretsClient
    key = UserSecretsClient().get_secret("GEMINI_API_KEY")
except Exception as exc:
    print("Kaggle secret GEMINI_API_KEY not available:", type(exc).__name__)
ENV = dict(os.environ, PYTHONPATH=str(WORK), TOKENIZERS_PARALLELISM="false")
SUMMARY["gemini_key_configured"] = bool(key)
if key:
    ENV["GEMINI_API_KEY"] = key
    from google import genai
    client = genai.Client(api_key=key)
    names = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions and "gemini" in m.name:
            names.append(m.name.replace("models/", ""))
    print("models supporting generateContent:", names)
    # Free-tier quotas are per model: probe the preferred models with one tiny request each
    # and use the first one that is not rate-limited. Quota IDs of any 429 are recorded.
    import re as _re
    from google.genai import errors as _gerr, types as _gtypes
    preferred = [p for p in ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-2.5-flash"] if p in names]
    probe, chosen = {}, None
    for model in preferred:
        try:
            client.models.generate_content(model=model, contents="Reply with the single word OK.",
                                           config=_gtypes.GenerateContentConfig(temperature=0.0, max_output_tokens=8))
            probe[model] = "ok"
            chosen = model
            break
        except _gerr.APIError as exc:
            text = str(exc) + " " + json.dumps(getattr(exc, "details", None), default=str)
            quota = sorted(set(_re.findall(r"quotaId['\"]?\s*[:=]\s*['\"]([A-Za-z0-9_\-]+)", text)))
            delay = _re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", text)
            probe[model] = {"http": getattr(exc, "code", None), "quota_ids": quota, "retry_delay_s": float(delay.group(1)) if delay else None}
        except Exception as exc:
            probe[model] = {"error": type(exc).__name__}
    print("model probe:", json.dumps(probe, indent=1))
    ENV["GEMINI_MODEL"] = chosen or (preferred[0] if preferred else "gemini-3.8-flash")
    SUMMARY["gemini_models_available"] = names
    SUMMARY["gemini_model_probe"] = probe
    SUMMARY["gemini_model"] = ENV["GEMINI_MODEL"]
    SUMMARY["gemini_quota_available"] = chosen is not None
    print("using model:", ENV["GEMINI_MODEL"], "" if chosen else "(every probed model is rate-limited: answers will be quota-blocked)")
else:
    print("LIVE LLM TESTS BLOCKED: add the Kaggle secret GEMINI_API_KEY and attach it to this notebook.")
(OUT / "run_summary.json").write_text(json.dumps(SUMMARY, indent=2))
'@

Add-Code @'
# 1. Unit tests that need neither the PDF nor the artifacts.
step("pytest_unit", [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_calculators.py", "tests/test_figure_evaluator.py",
     "tests/test_citation_validator.py", "tests/test_reasoning.py", "tests/test_api.py", f"--junitxml={OUT}/pytest_unit.xml"], cwd=WORK, env=ENV)
'@

Add-Code @'
# 2. Ingestion: integrity -> extraction -> curated verification -> chunks -> embeddings -> FAISS.
rc = step("build_strict", [sys.executable, "-m", "ingest.build", "--pdf", "data/Machine_Learning_Essentials.pdf", "--out", "artifacts", "--strict"], cwd=WORK, env=ENV)
if rc != 0:
    step("build_nonstrict_for_diagnostics", [sys.executable, "-m", "ingest.build", "--pdf", "data/Machine_Learning_Essentials.pdf", "--out", "artifacts"], cwd=WORK, env=ENV)
step("inspect", [sys.executable, "-m", "ingest.inspect_pdf", "--out", str(OUT / "inspection")], cwd=WORK, env=ENV)
'@

Add-Code @'
# 3. Full test suite, including tests on the real PDF and on the built artifacts.
step("pytest_all", [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", f"--junitxml={OUT}/pytest_all.xml"], cwd=WORK, env=ENV)
'@

Add-Code @'
# 4. API smoke test against a real uvicorn server.
import urllib.request, urllib.error
server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8000"], cwd=WORK, env=ENV,
                          stdout=open(OUT / "uvicorn.log", "w"), stderr=subprocess.STDOUT)
def call(method, path, body=None):
    req = urllib.request.Request("http://127.0.0.1:8000" + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
smoke = {}
for _ in range(120):
    try:
        smoke["health"] = call("GET", "/health"); break
    except Exception:
        time.sleep(2)
smoke["empty_question"] = call("POST", "/ask", {"question": ""})
smoke["blank_question"] = call("POST", "/ask", {"question": "   "})
smoke["docs_status"] = urllib.request.urlopen("http://127.0.0.1:8000/docs").status
# Two live questions over real HTTP (a text answer and a tool call); the full set runs in the evaluation.
for q in ["Which algorithms are slow to scale to big data?", "Loan tree: income above 40k, debt ratio 0.5. Approve?"]:
    smoke[q] = call("POST", "/ask", {"question": q}); time.sleep(4)
server.terminate(); server.wait(timeout=30)
(OUT / "api_smoke.json").write_text(json.dumps(smoke, indent=2, ensure_ascii=False))
SUMMARY["api_smoke"] = {k: (v[0] if isinstance(v, tuple) else v) for k, v in smoke.items()}
(OUT / "run_summary.json").write_text(json.dumps(SUMMARY, indent=2))
print(json.dumps(smoke, indent=2, ensure_ascii=False)[:6000])
'@

Add-Code @'
# 5. Evaluation: retrieval metrics always; end-to-end answers when the Gemini key is configured.
step("eval", [sys.executable, "-m", "eval.run_eval", "--sets", "benchmarks", "test", "dev", "--out", str(OUT / "eval")], cwd=WORK, env=ENV, timeout=5400)
'@

Add-Code @'
# 6. Collect artifacts and reports for download.
for name in ["manifest.json", "chunks.jsonl", "faiss.index", "curation_report.json", "extraction_report.json"]:
    src = WORK / "artifacts" / name  # artifacts are copied; the PDF is not
    if src.exists():
        (OUT / "artifacts").mkdir(exist_ok=True)
        shutil.copy(src, OUT / "artifacts" / name)
SUMMARY["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
SUMMARY["all_steps_exit_0"] = all(s["exit_code"] == 0 for s in SUMMARY["steps"].values())
(OUT / "run_summary.json").write_text(json.dumps(SUMMARY, indent=2))
print(json.dumps(SUMMARY, indent=2))
'@

$nb = [ordered]@{
  cells = $cells
  metadata = @{ kernelspec = @{ display_name = 'Python 3'; language = 'python'; name = 'python3' }; language_info = @{ name = 'python' } }
  nbformat = 4; nbformat_minor = 5
}
$json = $nb | ConvertTo-Json -Depth 12
New-Item -ItemType Directory -Force (Join-Path $root 'notebooks') | Out-Null
[IO.File]::WriteAllText((Join-Path $root 'notebooks\DocuMind_Kaggle_Execution.ipynb'), $json, (New-Object Text.UTF8Encoding($false)))
Write-Output "notebook written"
