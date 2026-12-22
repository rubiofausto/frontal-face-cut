"""从任务栏固定图标启动时用：不管当前在哪个文件夹都能找到程序。"""
import multiprocessing
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path[0] = str(Path(__file__).resolve().parent.parent)
    multiprocessing.freeze_support()
    from app.gui import main

    main()
