import os
import sys
import tempfile

# Testler gerçek veri dizinine dokunmasın: config import edilmeden önce ayarlanır.
os.environ["EAUTOML_BASE_DIR"] = tempfile.mkdtemp(prefix="eautoml_test_")
os.environ.pop("DATABASE_URL", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
