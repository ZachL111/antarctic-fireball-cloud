# Data

All source files were downloaded on 24 December 2026 and need no login. The
copy of the CNEOS list is unchanged. The three files of Himawari images are
cut-outs with unchanged raw counts and are not original files of the Japan
Meteorological Agency (JMA) or of NOAA. The other files are extracts from the
named sources or were computed from them.

| File | Content | Source |
|---|---|---|
| `cneos_2026-12-24.json` | Fireball list on 24 December 2026 | [CNEOS](https://cneos.jpl.nasa.gov/fireballs/), NASA/JPL |
| `fireballs.csv` | For the 15 fireballs examined: images used, times at which the limb was recorded, tangent heights searched, kind of sky, threshold, and the largest usual spread in the box on three other days, in the first and in the second image | chosen here, times from the headers of the images, spreads measured from images in the same archive |
| `himawari9_2023-03-11.npz` | Sky above the limb on 11 March 2023: nine blue images from 08:00 to 09:20 UT, and five other bands at 08:20 UT | [NOAA's archive of Himawari images](https://registry.opendata.aws/noaa-himawari), files named below |
| `himawari9_other_days.npz` | The same sky in blue images of 08:20 and 08:30 UT on 81 other days | same |
| `himawari_other_fireballs.npz` | Sky above the limb around 14 other listed fireballs, blue images of Himawari-8 (until December 2022) and Himawari-9 | same archive |
| `scores_other_days.csv` | Score of each place at 08:20 and 08:30 UT on 143 further days | measured from blue images in the same archive |
| `scores_near_other_fireballs.csv` | Scores near the places of the 13 other fireballs on three other days each | same |
| `swaths.csv` | First line and time of the last swath, time of the swath before it, and position of the satellite in 18 images | headers of the images |
| `wind_2023-03-11.csv` | Wind and temperature above 74.7 S, 79.5 E at 08 and 09 UT, for GFS also at 10 UT | [ERA5](https://doi.org/10.24381/cds.bd0915c6), read from [ARCO-ERA5](https://github.com/google-research/arco-era5), and [GFS](https://registry.opendata.aws/noaa-gfs-bdp-pds) |
| `noaa21_ice_2023-03-11.npz` | Red light lost on the ice between 08:17 and 08:41:51 UT, and computed shadows of the cloud | computed from images of [NOAA-20 and NOAA-21](https://registry.opendata.aws/noaa-jpss) and from the image of Himawari-9 of 08:39:40 UT |
| `reentries_2023-03-11.csv` | The 23 objects listed as re-entered on 11 March 2023, with the highest latitude of their orbits | [GCAT](https://planet4589.org/space/gcat), release 1.8.9 |

Times are UT, latitudes are negative in the south and longitudes negative in the
west. The limb is the edge of the Earth's disk, and places are counted in km
along it from the direction of the listed position. The tangent height of a line
of sight is its smallest height above sea level. A swath is one of the strips in
which the satellite records an image from north to south.

The files of Himawari images hold raw counts by image, line and column, with 0
where nothing was kept. Arrays named `first` or ending in `_first` give line and
column of the first element in the full image, counted from 1. Arrays named
`empty` or ending in `_empty` give the median count of empty space in the part
of each image that was read, at tangent heights above 110 km, or above 85 km for
the other fireballs. It cannot be found from the cut-outs.

- `himawari9_2023-03-11.npz`: `blue` with the nine images, `start` with their
  nominal times, and `band2` to `band6`. `wide` holds the first four images
  again with a longer stretch of the limb. They were cut out of the files
  `HS_H09_20230311_hhmm_B01_FLDK_R10_S1010.DAT.bz2` and those of bands 2 to 6,
  where `hhmm` is the nominal time.
- `himawari9_other_days.npz`: one array for each of the `days`, which are 18
  February to 10 March 2023 and 1 to 20 March of 2024, 2025 and 2026.
- `himawari_other_fireballs.npz`: one array for each fireball, with the images
  named in `fireballs.csv`. Images from before the fireball are included where a
  patch was found. For the fireballs of 2016 to 2018 the archive keeps a whole
  image in one file, `HS_H08_yyyymmdd_hhmm_B01_FLDK_R10_S0101.DAT.bz2`. For the
  later ones a file holds a tenth of the image. Except for 11 January 2025, the
  cut-out then ends with the tenth that contains the listed position.

The fireball of 11 January 2025 lies outside the rules of Section 5, so
`fireballs.csv` gives no kind of sky, threshold or spread for it. For the
fireball of 11 March 2023 it gives no spread.

The table `scores_other_days.csv` covers 1 to 15 and 17 February and 22 to 31
March 2023, and 1 to 28 February and 21 to 31 March of 2024, 2025 and 2026. The
archive has no file for 16 February 2023, and the ten days after the fireball
were left out. Only the last 700,000 bytes of each file were read, so the places
begin at -859, -704, -580 or -425 km, depending on the day, and end at 1342 km.

In `noaa21_ice_2023-03-11.npz` the array `light_lost` gives the share of red
light lost, as a mean over 3 km, on a grid of 1 km that reaches 300 km to all
sides of 75.45 S, 81.16 E. Rows run to the north and columns to the east.
`clear_4km` and `clear_1km` mark the ice farther than 4 and 1 km from ordinary
clouds. `shadow` holds the computed shadows for clouds from 15 km farther to 15
km nearer to Himawari-9 than the listed position, and `shadow_first` their first
row and column.

## Details of the measurements

These steps are not all in the paper, but they affect the numbers.

**Light above the limb (Section 3.1).** The count of empty space is subtracted.
The smooth sky is the exponential of a polynomial of degree 9 in tangent height
and 6 in place, fitted to the logarithm of the light within 1400 km of the
listed position (700 km for the other fireballs), weighted by the light, in
three passes that leave out outliers. The running median is subtracted from the
ratio of the light to this sky, and the rest is multiplied by the sky. The mean
over 5 km in height has the weights 1, 2, 3, 2 and 1. The usual spread at a
height is the median of the spreads at the five heights around it, and at least
0.05 counts. Places are taken every 31 km and count if at least 95 of 100 cells
of their box hold data.

**Layers and colours (Section 3.3).** The layers use values above three times
the usual spread. Their speeds are compared with the wind at their middle
height. The light in each band is summed over a box of 16 by 17 km above a
smooth sky fitted within 75 km outside a box of 26 by 23 km. Its uncertainty is
the scatter of the same sum at empty places every 30 km from -300 to 1500 km.

**Shadow (Section 4).** The other places lie in a square that reaches 300 km to
each side. Those closer than 45 km are left out, because their shadows fall on
the same dark streak, and so are those whose shadow comes within 15 km of the
one found. The number of separate places comes from the autocorrelation of the
map, as far as it exceeds 0.1 within 60 km. With 2, 5, 7, 8, 9, 12 and 15 km of
ice around the shadow 92, 38, 8, 1, none, none and 335 other places fit as well.

## Terms and acknowledgements

The files keep the terms of their providers. None of the providers has reviewed
or approved this work.

- **Himawari.** Himawari-8/9 data: Japan Meteorological Agency. "JMA
  Himawari-8/9 was accessed on 2026-12-24 from
  https://registry.opendata.aws/noaa-himawari." JMA and NOAA ask for
  attribution. The figure of the cloud in the paper was made from these data and
  processed by the author.
- **NOAA-20 and NOAA-21.** "NOAA Joint Polar Satellite System (JPSS) was
  accessed on 2026-12-24 from https://registry.opendata.aws/noaa-jpss."
- **ERA5.** Contains modified Copernicus Climate Change Service information
  2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Neither the
  European Commission nor ECMWF is responsible for any use that may be made of
  the Copernicus information or data it contains.
- **GFS.** "NOAA Global Forecast System (GFS) was accessed on 2026-12-24 from
  https://registry.opendata.aws/noaa-gfs-bdp-pds."
- **CNEOS, NASA/JPL.** Data of U.S. Government sensors, published by NASA/JPL's
  Center for Near Earth Object Studies (https://cneos.jpl.nasa.gov/fireballs/,
  retrieved on 2026-12-24), in the public domain.
- **GCAT.** Data from GCAT (J. McDowell, planet4589.org/space/gcat),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Rows and columns
  were selected here, and the highest latitude was computed from the
  inclination.
