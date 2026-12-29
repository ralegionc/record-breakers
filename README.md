# Can an AI predict heat it has never seen?

The newest weather forecasts come from AI. Models like GraphCast and Pangu-Weather learned from about 40 years of past weather, and they're very good. But the climate is getting warmer. What happens on a day that's hotter than *anything* in those 40 years?

Many people worry that such a model can't imagine it. I checked with every temperature record of the year 2020. **The worry is mostly unfounded. There's no wall at the old record.**

![Where records were broken in 2020](figures/fig1_record_map.png)

## The idea

Think of a child who has only ever seen numbers up to 100. Will it say "100" for everything larger? If the AI were like that, its forecasts would get stuck at the old record.

I compared three AI models with **HRES**, the European weather centre's best classic model. It doesn't learn from examples. It calculates the physics of the air.

What counts as a record? For every place on the map and every time of year: warmer than ever between 1979 and 2019. None of the models had seen a value like that for this place and season.

## The tricky part

AI models underestimate *every* extreme a bit. They like to be careful, because that's how they were trained. So if they get a record wrong, is it because it's a record, or only because it's extreme?

That's why I compare fairly: days with a record against days that were **just as unusual** but didn't break one.

**And would my test notice a wall?** I built one. I took the physics model and cut off everything above the old record. My test found it at once. So if the AI models had a wall, I'd see it.

## What I found

- The AI models predict records about as often as other events that are just as rare.
- Their mistakes don't grow with how far the record was broken.
- There's a tiny extra error on records, 0.01 to 0.05 of the normal variation. You wouldn't notice it.
- In long warm spells, they're about 0.1 degrees colder than the physics model.

Why does it work? I can only guess here. Perhaps because the models don't look at each place on its own. 38 degrees may be new for one city, but not for the planet.

## Try it yourself

```bash
git clone https://github.com/ralegionc/record-breakers
cd record-breakers
pip install -r requirements.txt
python fetch_era5.py
python fetch_forecasts.py
python analysis.py
python stats.py
python figures.py
```

It takes about half an hour. The program reads 11 GB from the internet and keeps about 3.5 GB.

## What it can't tell you

- **It's one year.** 2020 was warm, but a much hotter world in 2060 is a different question.
- **Only temperature.** Rain and storms could be different.
- **The map is coarse.** One point covers about 150 km, so a single hot city disappears in it.

## Finding your way around the code

| File | What it does |
|---|---|
| `clim.py` | Works out what's normal, and the old records |
| `analysis.py` | Compares forecasts and reality |
| `stats.py` | Calculates how certain the results are |
| `regime.py` | Looks at long warm spells |
| `config.py` | All settings |

Start with `analysis.py`.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) describes the three tests and all figures.
