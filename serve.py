#!/usr/bin/env python3
"""
serve.py - Standalone Zero-PyTorch OpenAI-Compatible Server for LiquidAI/LFM2.5-24B-A2B
Supports:
  - GET  /health, /v1/models
  - POST /v1/chat/completions (streaming SSE & non-streaming, <think> reasoning_content,
    native LFM2.5 Pythonic + JSON <|tool_call_start|>...<|tool_call_end|> tool calls,
    multi-slot GPU prefix caching, and zero-cost N-gram self-speculative decoding)
  - POST /v1/completions
Works on BOTH native Linux/WSL2 NVIDIA GPUs (`--backend cuda`) AND macOS USB4 (`--backend usb`).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from run_lfm25 import Lfm25Engine, default_model_dir

THINK_END = "</think>"
TOOL_START = "<|tool_call_start|>"
TOOL_END = "<|tool_call_end|>"
RE_TOOL_BLOCK = re.compile(r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>", re.DOTALL)


def _format_arg_value(v) -> str:
  if isinstance(v, str):
    esc = v.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n").replace("\r", "\\r")
    return f"'{esc}'"
  if isinstance(v, (dict, list)):
    return json.dumps(v, ensure_ascii=False)
  return str(v)


def _render_tool_calls_lfm(tool_calls: list[dict]) -> str:
  rendered = []
  for tc in tool_calls:
    fn = tc.get("function", tc)
    name = fn.get("name", "")
    args = fn.get("arguments", {})
    if isinstance(args, str):
      try:
        args = json.loads(args) if args.strip() else {}
      except Exception:
        args = {}
    if isinstance(args, dict):
      arg_strs = [f"{k}={_format_arg_value(v)}" for k, v in args.items()]
    else:
      arg_strs = []
    rendered.append(f"{name}({', '.join(arg_strs)})")
  return f"{TOOL_START}[{', '.join(rendered)}]{TOOL_END}"


def _parse_content_field(content) -> str:
  if content is None:
    return ""
  if isinstance(content, str):
    return content
  if isinstance(content, dict):
    return json.dumps(content, ensure_ascii=False)
  if isinstance(content, list):
    out = []
    for item in content:
      if isinstance(item, str):
        out.append(item)
      elif isinstance(item, dict):
        if item.get("type") == "text":
          out.append(str(item.get("text") or ""))
        elif item.get("type") == "image":
          out.append("<image>")
        else:
          out.append(json.dumps(item, ensure_ascii=False))
      else:
        out.append(str(item))
    return "".join(out)
  return str(content)


def build_lfm25_prompt(
  messages: list[dict],
  tools: list[dict] | None = None,
  enable_thinking: bool = True,
) -> tuple[str, bool]:
  """
  Matches LiquidAI/LFM2.5-24B-A2B official chat_template.jinja verbatim.
  Returns (prompt_text, prompt_ends_inside_think).
  """
  msgs = list(messages or [])
  system_prompt = ""
  if msgs and msgs[0].get("role") == "system":
    system_prompt = _parse_content_field(msgs[0].get("content"))
    msgs = msgs[1:]

  if tools:
    tool_strs = [t if isinstance(t, str) else json.dumps(t, ensure_ascii=False) for t in tools]
    prefix = "\n" if system_prompt else ""
    system_prompt = f"{system_prompt}{prefix}List of tools: [{', '.join(tool_strs)}]"

  out = ["<|startoftext|>"]
  if system_prompt:
    out.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")

  last_user_idx = -1
  for i, m in enumerate(msgs):
    if m.get("role") == "user":
      last_user_idx = i

  for i, m in enumerate(msgs):
    role = m.get("role", "user")
    out.append(f"<|im_start|>{role}\n")
    if role == "assistant":
      keep_thinking = i > last_user_idx
      thinking = m.get("reasoning_content") or m.get("reasoning") or m.get("thinking") or ""
      if isinstance(thinking, str) and thinking and keep_thinking:
        out.append(f"<think>{thinking}</think>")
      content = _parse_content_field(m.get("content"))
      if (not keep_thinking) and THINK_END in content:
        content = content.split(THINK_END)[-1].strip()
      out.append(content)
      if m.get("tool_calls"):
        out.append(_render_tool_calls_lfm(m["tool_calls"]))
      out.append("<|im_end|>\n")
    else:
      out.append(_parse_content_field(m.get("content")))
      out.append("<|im_end|>\n")

  if enable_thinking:
    out.append("<|im_start|>assistant\n<think>")
    return "".join(out), True
  out.append("<|im_start|>assistant\n<think></think>")
  return "".join(out), False


def parse_lfm25_tool_calls(raw_inner: str) -> list[dict]:
  """Parse LFM2.5 Pythonic [fn(k='v')] or JSON tool call payload safely."""
  s = raw_inner.strip()
  if not s:
    return []
  calls: list[dict] = []

  # 1. Native Pythonic syntax: [func(a='x', b=1), ...] or func(a='x')
  try:
    tree = ast.parse(s, mode="eval").body
    nodes = tree.elts if isinstance(tree, (ast.List, ast.Tuple)) else [tree]
    for node in nodes:
      if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
          fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
          fname = node.func.attr
        else:
          continue
        kwargs = {}
        for kw in node.keywords:
          if kw.arg is not None:
            try:
              kwargs[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
              kwargs[kw.arg] = ast.unparse(kw.value) if hasattr(ast, "unparse") else str(kw.value)
        calls.append({
          "id": f"call_{uuid.uuid4().hex[:12]}",
          "type": "function",
          "function": {"name": fname, "arguments": json.dumps(kwargs, ensure_ascii=False)},
        })
    if calls:
      return calls
  except Exception:
    pass

  # 2. Fallback JSON format: [{"name": ..., "arguments": ...}] or {"name": ..., "arguments": ...}
  try:
    obj = json.loads(s)
    items = obj if isinstance(obj, list) else [obj]
    for it in items:
      if isinstance(it, dict) and "name" in it:
        args = it.get("arguments", it.get("parameters", {}))
        if not isinstance(args, str):
          args = json.dumps(args, ensure_ascii=False)
        calls.append({
          "id": f"call_{uuid.uuid4().hex[:12]}",
          "type": "function",
          "function": {"name": str(it["name"]), "arguments": args},
        })
  except Exception:
    pass
  return calls


def split_reasoning_content_tools(text: str, started_in_think: bool) -> tuple[str, str, list[dict]]:
  reasoning = ""
  body = text
  if started_in_think:
    if THINK_END in text:
      reasoning, body = text.split(THINK_END, 1)
    else:
      # No closing </think> emitted yet -> treat entire text as reasoning
      reasoning, body = text, ""
  elif "<think>" in text and THINK_END in text:
    pre, rest = text.split("<think>", 1)
    reasoning, post = rest.split(THINK_END, 1)
    body = pre + post

  tool_calls: list[dict] = []
  def _collect(m):
    tool_calls.extend(parse_lfm25_tool_calls(m.group(1)))
    return ""

  clean_body = RE_TOOL_BLOCK.sub(_collect, body).strip()
  return reasoning.strip(), clean_body, tool_calls


def make_handler(engine: Lfm25Engine, lock: threading.Lock, model_id: str):
  tok = engine.tok

  class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
      sys.stderr.write(f"[serve] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, code: int, obj: dict):
      raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
      self.send_response(code)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(raw)))
      self.send_header("Access-Control-Allow-Origin", "*")
      self.end_headers()
      self.wfile.write(raw)

    def _send_sse_headers(self):
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream; charset=utf-8")
      self.send_header("Cache-Control", "no-cache")
      self.send_header("Connection", "close")
      self.send_header("Access-Control-Allow-Origin", "*")
      self.end_headers()

    def _sse(self, obj: dict | str):
      payload = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
      self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
      self.wfile.flush()

    def do_OPTIONS(self):
      self.send_response(204)
      self.send_header("Access-Control-Allow-Origin", "*")
      self.send_header("Access-Control-Allow-Headers", "*")
      self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
      self.end_headers()

    def do_GET(self):
      if self.path in ("/health", "/healthz", "/v1/health"):
        self._send_json(200, {
          "status": "ok",
          "model": model_id,
          "max_ctx": engine.max_ctx,
          "kv_dtype": engine.kv_dtype,
          "spec_mode": engine.spec_mode,
          "backend": engine.backend_name,
        })
      elif self.path in ("/v1/models", "/models"):
        self._send_json(200, {
          "object": "list",
          "data": [{
            "id": model_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "liquidai",
            "max_model_len": engine.max_ctx,
          }],
        })
      else:
        self._send_json(404, {"error": f"Unknown path {self.path}"})

    def do_POST(self):
      try:
        clen = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}
      except Exception as e:
        self._send_json(400, {"error": f"Invalid JSON: {e}"})
        return

      path = self.path.split("?", 1)[0]
      if path in ("/tokenize", "/v1/tokenize", "/v1/token/encode"):
        text = body.get("text")
        if text is None:
          text = body.get("prompt")
        if text is None:
          text = body.get("content", "")
        if not isinstance(text, str):
          self._send_json(400, {"error": "text/prompt/content must be a string"})
          return
        enc = tok.encode(text, add_special_tokens=False)
        ids = enc.ids if hasattr(enc, "ids") else list(enc)
        self._send_json(200, {"tokens": ids, "count": len(ids), "length": len(ids)})
        return

      if path in ("/v1/chat/completions", "/chat/completions"):
        self._handle_chat(body)
      elif path in ("/v1/completions", "/completions"):
        self._handle_completions(body)
      else:
        self._send_json(404, {"error": f"Unknown path {self.path}"})

    def _handle_chat(self, body: dict):
      messages = body.get("messages") or []
      tools = body.get("tools")
      max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
      temperature = float(body.get("temperature", 0.0))
      top_p = float(body.get("top_p", 1.0))
      top_k = int(body.get("top_k", 50))
      rep_pen = float(body.get("repetition_penalty", 1.0))
      stream = bool(body.get("stream", False))
      chat_kwargs = body.get("chat_template_kwargs") or {}
      enable_thinking = bool(chat_kwargs.get("enable_thinking", body.get("enable_thinking", True)))
      if str(body.get("reasoning_effort", "")).lower() == "none":
        enable_thinking = False
      stop_seqs = body.get("stop") or []
      if isinstance(stop_seqs, str):
        stop_seqs = [stop_seqs]

      prompt_str, in_think = build_lfm25_prompt(messages, tools=tools, enable_thinking=enable_thinking)
      prompt_ids = tok.encode(prompt_str, add_special_tokens=False).ids
      if len(prompt_ids) >= engine.max_ctx - 4:
        self._send_json(400, {"error": f"Prompt too long: {len(prompt_ids)} >= {engine.max_ctx}"})
        return

      req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
      created = int(time.time())
      stats: dict = {}

      if not stream:
        with lock:
          gen_ids = []
          for tid in engine.generate_stream(
            prompt_ids, max_tokens=max_tokens, temperature=temperature,
            top_k=top_k, top_p=top_p, repetition_penalty=rep_pen, stats_out=stats,
          ):
            if tid in engine.eos_ids:
              break
            gen_ids.append(tid)
        raw_text = tok.decode(gen_ids, skip_special_tokens=False)
        for sseq in stop_seqs:
          if sseq and sseq in raw_text:
            raw_text = raw_text.split(sseq, 1)[0]
        reasoning, content, tool_calls = split_reasoning_content_tools(raw_text, started_in_think=in_think)
        finish_reason = "tool_calls" if tool_calls else ("length" if len(gen_ids) >= max_tokens else "stop")
        msg: dict = {"role": "assistant", "content": content if (content or not tool_calls) else None}
        if reasoning:
          msg["reasoning_content"] = reasoning
        if tool_calls:
          msg["tool_calls"] = tool_calls
        self._send_json(200, {
          "id": req_id,
          "object": "chat.completion",
          "created": created,
          "model": model_id,
          "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
          "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(gen_ids),
            "total_tokens": len(prompt_ids) + len(gen_ids),
          },
          "timings": {
            "prefill_tok_s": round(stats.get("pf_tps", 0.0), 1),
            "decode_tok_s": round(stats.get("dec_tps", 0.0), 1),
            "avg_accept_len": round(stats.get("avg_al", 1.0), 2),
          },
        })
        return

      # Streaming SSE path
      self._send_sse_headers()
      self._sse({
        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
      })
      gen_ids: list[int] = []
      state_think = in_think
      in_tool = False
      tool_buf = ""
      tool_calls: list[dict] = []
      # O(1) incremental UTF-8 safe streaming decoder (avoids O(N^2) full-sequence decode!)
      pending_ids: list[int] = []
      tail_text = ""
      trimmed_after_think = False
      hit_stop = False

      with lock:
        for tid in engine.generate_stream(
          prompt_ids, max_tokens=max_tokens, temperature=temperature,
          top_k=top_k, top_p=top_p, repetition_penalty=rep_pen, stats_out=stats,
        ):
          if tid in engine.eos_ids:
            break
          gen_ids.append(tid)
          pending_ids.append(tid)
          decoded = tok.decode(pending_ids, skip_special_tokens=False)
          if "\ufffd" in decoded and len(pending_ids) < 6:
            continue
          piece = decoded
          pending_ids.clear()
          if not piece:
            continue

          if stop_seqs:
            tail_text = (tail_text + piece)[-128:]
            for sseq in stop_seqs:
              if sseq and sseq in tail_text:
                hit_stop = True
                break
            if hit_stop:
              break

          if state_think:
            if THINK_END in piece:
              r_part, c_part = piece.split(THINK_END, 1)
              if r_part:
                self._sse({
                  "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                  "choices": [{"index": 0, "delta": {"reasoning_content": r_part}, "finish_reason": None}],
                })
              state_think = False
              piece = c_part.lstrip("\n")
              trimmed_after_think = bool(piece)
              if not piece:
                continue
            else:
              self._sse({
                "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                "choices": [{"index": 0, "delta": {"reasoning_content": piece}, "finish_reason": None}],
              })
              continue

          if not trimmed_after_think:
            piece = piece.lstrip("\n")
            if piece:
              trimmed_after_think = True
            else:
              continue

          if not in_tool and TOOL_START in piece:
            before, after = piece.split(TOOL_START, 1)
            if before:
              self._sse({
                "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                "choices": [{"index": 0, "delta": {"content": before}, "finish_reason": None}],
              })
            in_tool = True
            tool_buf = after
            if TOOL_END in tool_buf:
              inner, rest = tool_buf.split(TOOL_END, 1)
              tool_calls.extend(parse_lfm25_tool_calls(inner))
              in_tool = False
              tool_buf = ""
              if rest.strip():
                self._sse({
                  "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                  "choices": [{"index": 0, "delta": {"content": rest}, "finish_reason": None}],
                })
            continue

          if in_tool:
            tool_buf += piece
            if TOOL_END in tool_buf:
              inner, rest = tool_buf.split(TOOL_END, 1)
              tool_calls.extend(parse_lfm25_tool_calls(inner))
              in_tool = False
              tool_buf = ""
              if rest.strip():
                self._sse({
                  "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                  "choices": [{"index": 0, "delta": {"content": rest}, "finish_reason": None}],
                })
            continue

          self._sse({
            "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
          })

      if tool_calls:
        for idx, tc in enumerate(tool_calls):
          self._sse({
            "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
            "choices": [{"index": 0, "delta": {"tool_calls": [{"index": idx, **tc}]}, "finish_reason": None}],
          })
      finish_reason = "tool_calls" if tool_calls else ("length" if (len(gen_ids) >= max_tokens and not hit_stop) else "stop")
      self._sse({
        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        "usage": {
          "prompt_tokens": len(prompt_ids),
          "completion_tokens": len(gen_ids),
          "total_tokens": len(prompt_ids) + len(gen_ids),
        },
      })
      self._sse("[DONE]")

    def _handle_completions(self, body: dict):
      prompt = body.get("prompt", "")
      if isinstance(prompt, list):
        prompt = prompt[0] if prompt else ""
      max_tokens = int(body.get("max_tokens", 256))
      temperature = float(body.get("temperature", 0.0))
      prompt_ids = tok.encode(str(prompt), add_special_tokens=False).ids
      if not prompt_ids:
        prompt_ids = [engine.bos_id]
      stats: dict = {}
      with lock:
        gen_ids = []
        for tid in engine.generate_stream(
          prompt_ids, max_tokens=max_tokens, temperature=temperature, stats_out=stats,
        ):
          if tid in engine.eos_ids:
            break
          gen_ids.append(tid)
      text = tok.decode(gen_ids, skip_special_tokens=False)
      self._send_json(200, {
        "id": f"cmpl-{uuid.uuid4().hex[:16]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [{"index": 0, "text": text, "finish_reason": "length" if len(gen_ids) >= max_tokens else "stop"}],
        "usage": {
          "prompt_tokens": len(prompt_ids),
          "completion_tokens": len(gen_ids),
          "total_tokens": len(prompt_ids) + len(gen_ids),
        },
      })

  return Handler


def main():
  ap = argparse.ArgumentParser(description="OpenAI-compatible server for LFM2.5-24B-A2B EXL3")
  ap.add_argument("--model-dir", type=str, default=None)
  ap.add_argument("--model-id", type=str, default="lfm2.5-24b-a2b")
  ap.add_argument("--host", type=str, default="0.0.0.0")
  ap.add_argument("--port", type=int, default=8080)
  ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "usb"])
  ap.add_argument("--device", type=int, default=0)
  ap.add_argument("--max-ctx", type=int, default=131072)
  ap.add_argument("--kv-dtype", default="q8", choices=["q8", "fp16"])
  ap.add_argument("--prefill-chunk", type=int, default=256, choices=[64, 128, 256])
  ap.add_argument("--prefix-slots", type=int, default=2)
  ap.add_argument("--prefix-max-toks", type=int, default=16384)
  ap.add_argument("--attn-splits", type=int, default=16)
  ap.add_argument("--spec", default="ngram", choices=["ngram", "off"])
  ap.add_argument("--chain-steps", type=int, default=8)
  ap.add_argument("--min-ngram", type=int, default=4)
  ap.add_argument("--max-draft", type=int, default=7)
  ap.add_argument("--k2-draft", type=int, default=3)
  args = ap.parse_args()

  eng = Lfm25Engine(
    model_dir=args.model_dir or default_model_dir(),
    max_ctx=args.max_ctx,
    kv_dtype=args.kv_dtype,
    prefill_chunk=args.prefill_chunk,
    prefix_slots=args.prefix_slots,
    prefix_max_toks=args.prefix_max_toks,
    attn_splits=args.attn_splits,
    spec_mode=args.spec,
    max_draft=args.max_draft,
    k2_draft=args.k2_draft,
    min_ngram=args.min_ngram,
    chain_steps=args.chain_steps,
    backend=args.backend,
    device_id=args.device,
  )
  lock = threading.Lock()
  srv = ThreadingHTTPServer((args.host, args.port), make_handler(eng, lock, args.model_id))
  print(f"[LFM2.5-24B-A2B] Serving OpenAI API on http://{args.host}:{args.port}/v1 (model={args.model_id})", flush=True)
  try:
    srv.serve_forever()
  except KeyboardInterrupt:
    pass


if __name__ == "__main__":
  main()
