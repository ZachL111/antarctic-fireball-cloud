# A cloud after the 11 March 2023 Antarctic fireball in Himawari-9 limb images

**Zachary J. Lewis** | Independent researcher

[zachthinksmedia@gmail.com](mailto:zachthinksmedia@gmail.com) | December 2026

[Read the paper](antarctic-fireball-cloud.pdf) | [LaTeX source](antarctic-fireball-cloud.tex) | [Verifier](verify.py) | [Data](data/README.md)

## Result

NASA's public [fireball list](https://cneos.jpl.nasa.gov/fireballs/) places the
event of 11 March 2023, 08:21:28 UT, with an energy of 1.1 kt (kilotons of TNT),
at 74.7 S, 79.5 E, 32 km above East Antarctica. In images of the weather
satellite Himawari-9 a small bright patch stands in the dark sky just above the
limb, the edge of the Earth's disk, in the direction of this position. It is
absent two minutes before the fireball and present in all seven images taken 8
to 68 minutes after it, while it grows from a narrow column to a streak about 50
km wide. It is very probably the cloud left by the fireball.

| Place and time | Highest score |
|---|---:|
| Listed position, after the fireball | 97.2 |
| Listed position, before the fireball | 2.6 |
| 14,466 other places on 225 days | 5.8 |
| 128 places at a seam of the images | 12.3 |

The score measures a bright patch in two successive images. A threshold of 8 was
fixed before any image of Himawari-9 from after the fireball was opened. A seam
is the border between two strips of an image. The 128 places at a seam were set
apart after their high scores had been seen. Farther along the limb than the
places counted, one more place exceeds the threshold on 11 March, with 8.4
already before the fireball.

The brightest part of the patch lies 1 km from the listed position along the
limb and, for a cloud at that position, about 33 km above sea level. The images
do not show how far away the patch is. The satellite Meteosat-9 also had the
place in view, but its images were not examined. What the cloud is made of
remains open. No earlier report of this cloud was found.

Such a patch also appeared near six of 13 other listed fireballs. Three of
these, and an ordinary high cloud near a seventh, reach thresholds fixed
beforehand. The other three were found only by looking at the images afterwards.
Divided by the energy of its fireball, the brightness of the cloud of 11 March
2023 lies within the range of these six. At the same ratio three of the other
seven fireballs would have left visible patches, but show none.

## Files

| File | Contents |
|---|---|
| [antarctic-fireball-cloud.pdf](antarctic-fireball-cloud.pdf), [antarctic-fireball-cloud.tex](antarctic-fireball-cloud.tex) | The paper and its source |
| [verify.py](verify.py), [verification.txt](verification.txt) | Program that recomputes the numbers in the paper, and its recorded output |
| [requirements.txt](requirements.txt) | The packages that the program needs |
| [data/](data/README.md) | Extracts of the images of the day and of other days, scores of other places, winds, ice and re-entries, with sources and terms |
| [figures/](figures) | The two figures of the paper |
| [SHA256SUMS](SHA256SUMS) | File hashes for this copy |

## Reading the argument

1. **Section 2.** The images, and how height and place are read from them.
2. **Section 3.** The patch above the listed position, the same measure at other
   places and on other days, and the growth, motion and colour of the cloud.
3. **Section 4.** A faint shadow on the ice, which is weak support, and two
   earlier searches that did not meet their criteria.
4. **Section 5.** A similar search for 13 other listed fireballs.
5. **Sections 6 and 7.** High clouds, stars, volcanoes, rockets and re-entering
   objects, and what the data leave open.

## Reproduction

Run the following with Python 3.9 or later.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -I -B verify.py
```

The program checks 69 statements of the paper against the files in `data/` and
takes less than a minute. The expected output is in
[verification.txt](verification.txt). With the option `--figures` the program
also redraws the figures. To rebuild the PDF, use Tectonic or two passes of
pdfLaTeX.

```sh
tectonic antarctic-fireball-cloud.tex
```

## Status and disclosure

This is an unrefereed preprint and has not undergone human peer review. The
verifier covers the arithmetic and the stated comparisons. It does not vouch for
the source data. Section 8 of the paper lists what the verifier leaves out.

Zachary J. Lewis is the sole author. The author credits **Claude Opus 5.6** and
**Claude Fable 5.2** (Anthropic) as AI research assistants. AI tools helped find
the cloud, write the analysis code and prepare the manuscript.

The [MIT licence](LICENSE) covers the code and the text. The files in `data/`
keep the terms of their providers, given in [data/README.md](data/README.md).
