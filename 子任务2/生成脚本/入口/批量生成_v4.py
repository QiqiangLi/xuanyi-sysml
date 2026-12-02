"""运行按题等权 v4 的批量生成入口。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "训练脚本" / "运行依赖_v4" / "scripts"
sys.path.insert(0, str(SCRIPTS))
from generate_v4_grouped import main

if __name__ == "__main__":
    main()
