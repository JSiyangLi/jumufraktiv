# NGC 2516 X-ray segment data

Input of `examples/ngc2516_xray_bpl.py`: photon counts of 86 X-ray sources in
the open cluster NGC 2516, from Chandra HRC-I ObsID 27. The docstring of that
script describes the observation and the model.

A *segment* is the isolated part of one source region or the intersection of
two regions. There are 87 segments: 84 isolated sources with one each, and one
overlapping pair with two private segments and one shared segment.

## Files

Each of the first four files has 88 rows, 87 for the segments and one for the
rest of the field. The rest of the field is the **last** row of `xYroi.txt` and
the **first** row of the other three, so row `s` of `xYroi.txt` belongs to row
`s + 1` of `xAroi.txt`, `xEroi.txt` and `xRmat.txt`. `load_xray_segments` in the
script applies this shift and checks the shapes.

| File | Columns | Content |
|---|---|---|
| `xYroi.txt` | row index, value | photon count |
| `xAroi.txt` | row index, value | area in pixels |
| `xEroi.txt` | row index, value | used by the script as the average effective area, see below; 0 for the rest of the field |
| `xRmat.txt` | 86, one per source | fraction of the photons of source `i` that fall in the segment; every column sums to 0.9 |
| `cbind_bkgd.txt` | labelled lines | background region: photon count, area in pixels, rate (count divided by area), radius in pixels, and a "Max theta" that the script does not use |

`pictures/` holds four images of the field that the script displays.

## To be confirmed by the author

- **Unit of `xEroi.txt`.** The values for the segments lie between 5.9e6 and
  1.18e7. The script calls them effective areas and multiplies them by the
  exposure time, 5e4 s. Divided by 5e4 s they are 118 to 237.
- **Background.** The rest of the field has 2.35 times as many counts per pixel as
  the background region. Whether both were selected in the same way is not recorded.
- **Processing.** The software versions and settings that produced the four
  segment files, the background region and its exclusions, and the meaning and
  unit of "Max theta".
- **Pictures.** How they were made and what each symbol marks.
- **Licence and terms of use** of the data files and the pictures, and how to
  cite them.
