"""
LumaInspect — Agentic Edge AI for Steel Defect Detection
=========================================================
Entry point for the application.

Threading architecture (Phase G wires this up fully):
  Main thread  : CustomTkinter GUI + VideoCapture loop
  CV worker    : U-Net inference + severity calculation  (engine/worker.py)
  GenAI thread : LLM API call → ticket generation        (agent/pipeline.py)

Communication between threads uses queue.Queue objects to keep the GUI thread
non-blocking at all times.
"""

# Phase G (G1) will implement full thread orchestration here.
# This stub exists so the package is importable from the start.

if __name__ == "__main__":
    # Placeholder: launch the GUI application.
    # Will be replaced in Phase F/G with:
    #   from gui.app import LumaInspectApp
    #   app = LumaInspectApp()
    #   app.mainloop()
    print("LumaInspect — entry point ready. GUI implementation begins in Phase F.")
