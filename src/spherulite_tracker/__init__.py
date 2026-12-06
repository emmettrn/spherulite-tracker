"""spherulite-tracker: measure spherulite growth and nucleation from microscope video.

Pipeline
--------
1. ``spherulite track``       video -> frames (optionally rectified) -> SAM 2 masks -> growth.csv
2. ``spherulite count``       click nucleation centers -> nucleation site density
3. ``spherulite micrographs`` labeled melt / partial / final stills with a scale bar
4. ``spherulite fit``         growth rates, comparison plots, summary table, relative
                              Hoffman-Lauritzen barrier terms across samples
"""

__version__ = "0.1.0"
