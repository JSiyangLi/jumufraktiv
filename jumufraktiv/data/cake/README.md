# Breaking angles of 270 chocolate cakes

Input of the cake-baking tutorial, `docs/tutorials/cake_baking.py`.

`cake.csv` has one row for each batch of batter. `recipe` is A, B or C, and `batch`
numbers the 15 batches of a recipe. Batches with the same number belong to one round of
baking, an assumption of Cochran and Cox (below) that the angles support. The six other
columns are the breaking angles, in degrees, of the six cakes from that batch. The name
of a column is the baking temperature in degrees Celsius.

## Source

Frances E. Cook measured the cakes for *Chocolate cake: I. Optimum baking temperature*
(Master's thesis, Iowa State College, 1938). The angles were published in W. G. Cochran
and G. M. Cox, *Experimental Designs*, 2nd edition (Wiley, 1957), page 300.

The values are those of the copy distributed with the R package lme4, in a different
layout. The thesis prints the mean angle for each recipe and temperature. Fourteen of
the eighteen means agree with this file. The other four differ by half a degree in the
total of their fifteen cakes, probably because half degrees were rounded before the
individual angles were published.

The help page of the R data set gives the temperatures in degrees Fahrenheit. They are
in degrees Celsius: the thesis lists 175 °C as 347 °F.
