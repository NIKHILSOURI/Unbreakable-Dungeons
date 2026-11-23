"""Inject exported scenes into the viewer template.  python build_viewer.py scenes.json out.html"""
import sys, os, json
here = os.path.dirname(os.path.abspath(__file__))
scenes = open(sys.argv[1]).read(); json.loads(scenes)
tpl = open(os.path.join(here, "viewer_template.html"), encoding="utf-8").read()
html = tpl.replace("/*DATA*/", scenes.replace("</", "<\\/"))
open(sys.argv[2], "w", encoding="utf-8").write(html); print("wrote", sys.argv[2], len(html) // 1024, "KB")
