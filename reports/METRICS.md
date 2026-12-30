# What each number means

How each measure in this project is calculated, and what to watch out for.

## 1. Counts

### Total landslides
- **What:** number of rows in the NASA Global Landslide Catalog (landslides, debris flows, rockfalls).
- **Watch out:** the catalog only has what got reported, so it is not every landslide in the world.

### Landslides in 2010–2017
- **What:** landslides dated from 2010-01-01 to 2017-12-31.
- **Why these years:** the changepoint test finds a jump in reporting in late 2006 (K = 28,257, p < 10⁻⁴⁹).
  Before 2010, a rising count mostly means more reporting, not more landslides.

## 2. Deaths

### Share of landslides that killed someone
- **Formula:** landslides with at least one death ÷ all landslides.
- **Two versions:** only rows with a reported death count (N = 9,648), or missing counts treated as zero (N = 11,033).
- **Watch out:** 1,385 rows have no death count. Treating them as zero drops the share from 25.31% to 22.13%.

### Deaths when someone died
- **What:** average, median, 90th and 95th percentile of deaths, only for landslides with at least one death.
- **Watch out:** a few disasters pull the average up a lot (for example 5,000 deaths at Kedarnath in 2013),
  so the average (12.72) is far above the median (3.0).

## 3. Season

### Pull toward one date (Rayleigh R̄)
- **Formula:** turn each day of the year into an angle, θ = 2π · day / 365.25. Average the cos and sin of
  all angles. R̄ is the length of that average: R̄ = √(cos̄² + sin̄²). The test score is Z = n · R̄².
- **Reading it:** R̄ is between 0 and 1. Near 0 means spread evenly over the year; near 1 means all on the same date.

### Busiest vs quietest season
- **Formula:** landslides in the busiest season ÷ landslides in the quietest season.
- **Note:** seasons are flipped for the southern hemisphere (Dec–Feb is summer there).

## 4. Unevenness between countries

### Gini score
- **Formula:** G = Σᵢ Σⱼ |xᵢ − xⱼ| / (2n² · mean). 0 means every country has the same count; 1 means one country has everything.
- **Range:** 95% range from 1,000 bootstrap resamples (fixed seed).
- **Watch out:** a high score here (above 0.85) mostly shows that a few rich countries report a lot (for example
  Oregon's road department), not where landslides really happen.

## 5. Model scores (death prediction)

### ROC-AUC
- **What:** pick one deadly and one non-deadly landslide at random. ROC-AUC is how often the model gives the deadly one the higher risk.
- **Reading it:** 0.5 is a coin flip, 1.0 is perfect. The random forest scores 0.84; the simple rule scores 0.57.
- **Why not accuracy:** only 18.5% of test landslides were deadly, so guessing "nobody dies" every time is already 81% accurate while being useless.

### F1
- **What:** balances precision (of the landslides flagged deadly, how many were) and recall (of the deadly ones, how many were flagged).
- **Formula:** F1 = 2 · precision · recall / (precision + recall). A landslide is flagged when its predicted risk is above 0.3.

### Brier score
- **What:** the average squared gap between the predicted risk and what happened (1 = deadly, 0 = not). Lower is better.

### Time split
- **What:** trained on landslides up to 2015, tested on 2016-2017. The model never sees the test years, like predicting the future.
