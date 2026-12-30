t = open("web/template.html").read()
t = t.replace("__SCORECARD__", open("output/scorecard.json").read()).replace("__VALIDATION__", open("output/validation.json").read())
open("output/scorecard.html", "w").write(t); print("Wrote output/scorecard.html")
