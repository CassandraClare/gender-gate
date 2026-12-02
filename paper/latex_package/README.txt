Compile (needs a TeX Live install with the ACL requirements: times, microtype, inconsolata, enumitem, booktabs):
  pdflatex main && bibtex main && pdflatex main && pdflatex main
main.tex          anonymous review format (ACL style, line numbers)
main_preprint.tex same text, preprint format (page numbers, no line numbers) for reading
Files: acl.sty and acl_natbib.bst are from github.com/acl-org/acl-style-files; refs.bib is the bibliography; figs/ has the five figures (300 dpi PNG).
Regenerate from the sources in gender_gate/paper: build_draft.py (tables and text) then md2tex.py.
