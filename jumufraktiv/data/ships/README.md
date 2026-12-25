# Wave damage to cargo ships

Input of the ship-damage tutorial, `docs/tutorials/ship_damage.py`.

Each row of `ships.csv` is a group of ships of one type, built in one period and
operated in one period.

| Column | Content |
|---|---|
| `type` | ship type, A to E |
| `built` | period of construction |
| `operated` | period of operation |
| `service_months` | total months in service |
| `incidents` | number of damage incidents |

Six combinations had no service and have no row. Ships built in 1975–79 cannot have
operated in 1960–74, which accounts for five of them. The sixth is type E, built in
1960–64 and operated in 1975–79.

## Source

P. McCullagh and J. A. Nelder, *Generalized Linear Models*, 2nd edition (Chapman and
Hall, 1989), section 6.3.2. The values are those of the copy distributed with the R
package MASS, in a different layout. A Poisson regression on them reproduces the
estimates that McCullagh and Nelder published.
