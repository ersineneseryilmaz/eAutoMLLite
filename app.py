"""eAutoMLLite giriş noktası (Hugging Face Spaces bu dosyayı çalıştırır).

Uygulama kodu `eautomllite/` paketindedir; ayrıntılar için README.md.
"""
from eautomllite import config
from eautomllite.ui import build_demo, launch_kwargs, startup

startup()
demo = build_demo()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=config.CONCURRENCY_LIMIT).launch(**launch_kwargs())
