"""Isolate the httpstan disk cache for model processes and their spawned children."""
import os

if os.environ.get("BENCH_HTTPSTAN_CACHE"):
    from stanbench.worker import isolate_httpstan_cache
    isolate_httpstan_cache()
