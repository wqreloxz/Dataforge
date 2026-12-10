# DataForge 0.3 beta

[Русская версия](README.ru.md)

A single-file Python desktop program. It collects texts from several sources, cleans and mixes them into a dataset, then trains a small GPT model from scratch or fine-tunes a pretrained model with LoRA on an ordinary PC. Training is built to stay light on the machine. The result is a model you can chat with, serve through a local OpenAI-compatible API, or run standalone.

Dark interface, Russian and English switch, no external GUI libraries.

## Install and run

```
python dataforge.py
```

Or run `start.bat` (Windows) or `start.sh` (Linux, macOS): they create a virtual environment and install `requirements.txt` on the first run.

- Python 3.9 or newer with tkinter.
- Training from scratch: `pip install torch` (2.0 or newer).
- Fine-tuning and synthetic data: `pip install torch transformers peft`.
- Optional: `pypdf` (PDF input), `pyarrow` (Parquet export), `psutil` (memory readout).
- Without torch the data part still works.

## Tabs

- Data: sources with weights, cleaning options.
- Training: mode, time budget, model size, base model, resource usage, precision, autosave, recovery, dialog mode, estimate.
- Progress: loss, gradient norm and learning rate charts, training settings, live numbers, log.
- Dataset: options (append, synthetic data), versions, export, statistics, samples.
- Runs: history of runs, comparison, evaluation of the current model.
- Model: chat with history, text continuation, local API server, zip export.

Header: presets (save and load all settings). Bottom bar: start, dataset only, pause, stop, CPU, memory and GPU readout, notification on finish.

## Low resource use

The "PC load" setting in the Training tab:

| Level | CPU threads | Load cap | Priority | Batch |
|-------|-------------|----------|----------|-------|
| Eco | 50 percent | 60 percent | low | half batch, 2 accumulation steps |
| Balanced | 75 percent | 90 percent | slightly lower | full |
| Maximum | 100 percent | 100 percent | normal | full |

The load cap makes the loop sleep after each step, so the average CPU use stays under the cap. The time budget stays wall-clock. Other measures: tokens are kept as 16-bit arrays, the text is released after tokenization, the model size is chosen from the measured speed under the chosen limits, bf16 is used where the CPU or GPU supports it, optional `torch.compile`, int8 inference for the Model tab.

## Project folder layout

```
<projects folder>/<name>/
  dataset/     train.txt  val.txt  dataset.jsonl  meta.json
               chat.jsonl  chat_train.txt  chat_val.txt  synthetic.jsonl  versions/
  model/       config.json  run_model.py
               from scratch: model.pt  tokenizer.json
               fine-tuned:   adapter/  merged/
  runs/        run-<date>.json
  checkpoint/  (only while a run is unfinished)
  logs/        run-<date>.log
  export/      dataset/
  <name>_model.zip
```

## Functions

### read_folder, read_file, read_docx, read_pdf
Read `.txt .md .rst .log .html .docx .pdf .json .jsonl`. JSON contributes long string values.

### decode_bytes, html_to_text
Encoding detection (UTF-8, UTF-16, cp1251, cp866, koi8-r, cp1252) and HTML to text.

### fetch_wikipedia, fetch_gutenberg, strip_gutenberg, parse_feed, fetch_rss, load_robots, crawl_site, fetch_urls, collect_source
Sources: Wikipedia or Wikisource by topic, Project Gutenberg through Gutendex, RSS and Atom, a polite site crawl that obeys `robots.txt`, a URL list. `collect_source` dispatches one source record.

### split_paragraphs, detect_lang, lang_ok, ParagraphFilter, NearDup
Paragraph splitting (hard-wrapped lines are joined), language detection, filtering by length, letters, language and keywords, near-duplicate detection (similarity 0.85).

### build_dataset
Cleans, deduplicates across sources, holds out 5 percent of each source for validation, mixes by weight (a small source repeats up to 4 times). With `append` the new data is deduplicated against the existing dataset and added to it. Without `append` the previous dataset is archived first.

### snapshot_dataset, list_versions, restore_version
Dataset versions in `dataset/versions/` (the last 5 are kept). Restoring a version archives the current one first.

### export_dataset
Writes `train.jsonl` and `validation.jsonl` (Hugging Face layout with a dataset card), `parquet` files when `pyarrow` is installed, and `chat.jsonl` when present.

### extract_dialogs, pairs_from_record, chat_pairs_from_folder
Dialog pairs from dash dialogs, "Question/Answer" and "Q/A" blocks, and JSON records (`instruction/output`, `question/answer`, `prompt/response`, `messages`, `conversations`).

### render_pair, write_chat_pairs, build_chat_dataset
Dialog format: `<|user|>`, `<|assistant|>`, `<|end|>`. `build_chat_dataset` writes `chat_train.txt` and `chat_val.txt` and mixes in about 30 percent plain text to keep the language fluent.

### chat_prompt, cut_reply, prompt_from_messages
Build a prompt with history (trimmed to the last turns) and cut the reply at the end marker. Used by the Model tab, the API server and `run_model.py --chat`.

### synthesize
Uses an instruct model (default `Qwen/Qwen2.5-0.5B-Instruct`) to write one question for each of N paragraphs (adds dialog pairs) or to paraphrase them (appends new paragraphs to the dataset). Results are also saved in `synthetic.jsonl`.

### train_bpe, Tokenizer, GPT
Pure Python BPE and a small GPT (learned positions, pre-norm, GELU, tied embeddings).

### detect_hw, cpu_bf16, amp_device, amp_context, bench_flops
Device detection, bf16 support check, autocast selection, real matrix multiplication benchmark.

### apply_resources, restore_resources, nap
Apply the load level: thread count, process or thread priority (Linux and Windows), load cap by sleeping, gradient accumulation. `restore_resources` returns threads and priority afterwards.

### autotune, resume_plan, estimate_plan
Model size, context, batch, learning rate, dropout and epochs from the measured speed, the budget and the token count. `estimate_plan` shows the result in advance in the Training tab.

### make_optimizer, probe_lr
AdamW with weight decay 0.1 for matrices and 0 for biases and norms. `probe_lr` is the optional quick trial: 5 candidate rates, 30 steps each on the same batches, picks the best rate and takes 80 percent of it.

### run_loop
The training loop for both modes: warmup and cosine decay, gradient accumulation, gradient clipping at 1.0, periodic validation, best checkpoint, early stop, NaN guard, pause, autosave, throttling, resume from a saved step. Each evaluation reports: step, epoch, train and validation loss, perplexity, gradient norm, weight norm, learning rate, tokens per second. These feed the charts and the live line.

### describe_settings, weight_norm, to_float
The "Training settings" panel text (optimizer, schedule, loss function, weight initialization, weight decay, clipping, batch, precision, parameters, threads) and helpers.

### write_checkpoint, load_checkpoint, save_atomic
Atomic checkpoint writes (model, optimizer, step, elapsed time). An unfinished run can be recovered with "Recover an interrupted run". Pause saves a checkpoint too. A finished run deletes it.

### train_model, train_scratch
Scratch mode: tokenizer, planning, optional LR trial, training, atomic save, run record, runner.

### pick_base_model, lora_targets, hf_encode, finetune_model, finetune_run
Fine-tune mode with LoRA rank 16: `rugpt3small` for Russian on CPU, `SmolLM2-360M` for other text on CPU, `Qwen2.5-0.5B` and `Qwen2.5-1.5B` for GPUs. Any Hugging Face id or local folder works. Saves `adapter/` and `merged/`.

### run_record, save_run, list_runs
Every run is saved in `runs/` with its settings, final loss, perplexity, bits per character and the whole curve.

### eval_windows, evaluate_model
Evaluate the current model on validation text: loss, perplexity, bits per character (bits per character is comparable between tokenizers, so scratch and fine-tuned models can be compared).

### generate_text, hf_generate, load_model, load_generator, quantize_int8
Sampling for both model kinds, `only_new` returns just the continuation. int8 dynamic quantization for CPU inference (it only affects linear layers, so GPT-2 style models gain nothing).

### ApiServer
Local OpenAI-compatible server on 127.0.0.1 using only the standard library: `GET /v1/models`, `POST /v1/chat/completions` (also with `stream`), `POST /v1/completions`. No CORS headers, bound to localhost only.

### read_cpu_times, process_rss_mb, ResourceMonitor, format_resources
CPU load, memory and GPU memory readout without extra packages on Linux and Windows.

### module_source, source_of, write_runner
`run_model.py` is built from the source of the same classes. `--chat` turns on the dialog format with history.

### export_bundle
Zips `model/` with `HOW_TO_RUN.txt`.

### sample_dataset, chart_polylines, LossChart, SourceDialog, App
Dataset sampling, chart scaling and drawing (any number of series), the source dialog and the main window with presets in `~/.dataforge_presets.json`.

### run_pipeline
Collect sources, build the dataset (or append), synthesize, build dialog data, then train or fine-tune. With no sources the existing dataset is reused.

## GGUF export

For a fine-tuned model take `convert_hf_to_gguf.py` from the llama.cpp repository and run `python convert_hf_to_gguf.py merged --outfile model.gguf`. Scratch models use a custom architecture and cannot be converted this way.

## Executable

`python build_exe.py` builds a small dataset-only executable. `python build_exe.py --with-torch` also bundles torch and transformers (very large).

## Beta limits

- On a plain CPU a scratch model has 0.4 to 1 million parameters. It learns the style and vocabulary of the texts but does not reason. Fine-tuning a pretrained model or using a GPU gives far better results.
- Dialog pairs extracted from raw texts are only as good as the texts. For good dialogs add instruction datasets (JSON) or use the synthetic questions.
- Web sources depend on third-party services and site rules. Check the licenses of the texts you train on.
