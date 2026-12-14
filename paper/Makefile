TEX = manuscript_apl_cp
BIB = refs_apl_cp.bib

.PHONY: all pdf jphysb preview clean

all: pdf

pdf: $(TEX).pdf

$(TEX).pdf: $(TEX).tex $(BIB)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex
	bibtex $(TEX)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex

jphysb: manuscript_jphysb.tex refs.bib
	pdflatex -interaction=nonstopmode -halt-on-error manuscript_jphysb.tex
	bibtex manuscript_jphysb
	pdflatex -interaction=nonstopmode -halt-on-error manuscript_jphysb.tex
	pdflatex -interaction=nonstopmode -halt-on-error manuscript_jphysb.tex

preview: $(TEX).pdf
	mkdir -p preview
	pdftoppm -png -r 150 $(TEX).pdf preview/page

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *Notes.bib
	rm -rf preview
