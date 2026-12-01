"""Windows visual application entry point."""
import json
from pathlib import Path
import sys


def main():
    if len(sys.argv) in {3, 4, 5} and sys.argv[1] == "--package-check":
        # The build runs this inside the frozen process, including Blender if supplied.
        report = Path(sys.argv[2])
        try:
            import tkinter as tk
            from guided_app import GuidedApp, analyze, load_for_review
            from scene_project import DEFAULT_BLENDER
            from unified_scene import render_preview

            root = tk.Tk()
            root.withdraw()
            app = GuidedApp(root)
            result = {"gui": True, "blender": str(DEFAULT_BLENDER)}
            if len(sys.argv) >= 4:
                project, solution = load_for_review(Path(sys.argv[3]))
                app._use_project(project, solution, path=Path(sys.argv[3]))
                image = render_preview(project, solution, project.get("entry_frame", 0), DEFAULT_BLENDER, lambda _: None)
                image.save(report.with_suffix(".png"))
                result.update(shots=len(project["shots"]), objects=len(project["entities"]), preview=list(image.size))
            if len(sys.argv) == 5:
                scanned, state = analyze(Path(sys.argv[4]), False, lambda _: None)
                result["analysis"] = {
                    "frames": scanned["frame_count"],
                    "motion_tracks": sum(1 for track in state["entities"].values()
                                         if any(state and state.get("joints") for state in track)),
                    "scene_objects": scanned["guided_status"].get("scene_objects", 0),
                }
            root.update_idletasks()
            root.destroy()
            report.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        except Exception:
            import traceback
            report.write_text(traceback.format_exc(), encoding="utf-8")
            raise SystemExit(1)
        return
    from guided_app import main as app_main

    app_main()


if __name__ == "__main__":
    main()
