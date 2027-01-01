# Funding risk in two cases

A good asset can still ruin its owner if the money behind it can be pulled first. This project models two cases where that was the central question:

- **Blackstone, 2008.** Buying Citigroup's leveraged loans at 83 cents on the dollar, with Citigroup lending 75% of the price and able to call for collateral if the loans fall below 66.4.
- **Silicon Valley Bank, 2021 to 2023.** Long bonds paid for with deposits that were almost all uninsured and could leave in a day.

![Equity left as assets fall](charts/comparison.png)

| | Blackstone | SVB |
|---|---|---|
| Asset risk | Borrower defaults | Rising interest rates |
| Fall in asset value that uses up equity | 25.0% | 13.0% |
| When funding can be pulled | Loan mark falls 20% | At any time |
| Cash needed | USD 0.3bn to 1.0bn at a mark of 60 | Over USD 40bn left on 9 March 2023 |
| What it had | Buyers choose their reserve up front | USD 39.9bn of cash and AFS bonds at year-end 2022 |

## Blackstone: a good price, if you can wait

- **Value.** The loans are worth 97 per 100 of face on historical default rates and about 89 on the default rates implied by credit default swaps. Both are above the price of 83.
- **Return.** The seller's loan lifts the expected return from 10.1% to 21.3% on historical defaults. On CDS-implied defaults it goes from 8.2% to 15.1%.
- **Risk.** In 100,000 simulated paths, the chance of losing money rises from 5% to 16% once debt is added. Heavier tails in the default model barely change this, because the CDS-implied default rates are already so high.
- **Collateral call.** At a mark of 60 after one year, the call is USD 345m or 992m depending on how the contract defines it. Buyers who pay and hold still earn 16% to 19%. Buyers who must sell lose about 91% of their equity.

- **Reserve.** With collateral calls inside the simulation, a call comes in 13% of paths. With no cash in reserve, every one of them ends in a forced sale, and the chance of a loss is 24%. With USD 1bn in reserve, forced sales fall to 1% even under the stricter contract.

![Chance of a forced sale by reserve](charts/blackstone_reserve.png)

The calls were a real risk: the average US leveraged loan hit a low of 63.29 in December 2008, below the 66.4 trigger.

## SVB: a loss that stayed hidden until depositors left

- **Rate risk.** At year-end 2021, a rise in yields of about 330 bp was enough to use up all equity.
- **Hedge.** SVB's USD 10.7bn of swaps covered about 6% of the rate risk in its bonds.
- **Backtest.** SVB reported a loss of USD 16.6bn on its bonds in 2022. Applying the actual 273 bp rise in the 5-year yield to a fixed duration gives 13.5bn. Repricing the mortgage bonds in full, with slower prepayments as rates rise, gives 18.0bn. The range is 13.3bn to 21.0bn, depending on mortgage assumptions. The model is calibrated on 2021 data only, and predicts the same rise in duration that SVB later reported: from 4.1 to 6.2 years.
- **Deposits.** Cheap deposits become more valuable when rates rise, which hides the damage. At year-end 2022, equity with bonds at market value was about USD 20bn if every depositor stayed, and 2bn if all the uninsured left.
- **Run.** Selling any held-to-maturity bond forces the whole hidden loss onto the books. At year-end 2022 that happened after USD 39.9bn of withdrawals, and took equity from 16.0bn to 0.9bn.

![SVB run](charts/svb_run.png)

## One score for both

The funding score runs from 0 to 100 and shows how much of a stress each position can take. It has two parts: does equity cover the loss, and does cash cover what funders ask for? The lower part is the total, because one cannot make up for the other.

| | Equity | Cash | Score |
|---|---|---|---|
| Blackstone, USD 1bn in reserve | 90 | 100 | **90** |
| SVB, year-end 2021 | 100 | 90 | **90** |
| SVB, year-end 2022 | 60 | 93 | **60** |

The stress is a loan price of 60 for Blackstone. For SVB it is another 200 bp on rates while 25% of uninsured deposits leave. The levels are a choice, set in `data/stress.json`. The score compares a position with its own stress and is not a probability of failure.

## Run it

```
pip install -r requirements.txt
python run_blackstone.py
python run_svb.py
python compare.py
streamlit run app.py      # interactive version
python -m pytest
```

`fundrisk/core.py` holds what the cases share: discounting, IRR and the equity cushion. Each case has its own folder.

## Method and limits

**Blackstone.** CDS-implied default probability is the spread divided by the loss on the senior unsecured note that the CDS refers to. Issuers without a quote get the weighted average spread. The simulation uses a one-factor Gaussian copula with 25% correlation and a common recovery shock. Those two settings are assumptions. A Student t copula is included as an alternative. Loans still performing are repaid at par in year five, which drives more than half of the value. Collateral is tested once a year, while the real contract tests quarterly. Loan spreads are assumed to have a yearly volatility of 50%. This matters a lot: at 30% a call comes in about 2% of paths, and at 70% in about 26%.

**SVB.** The mortgage part of the bonds is modelled as one pool with assumed loan terms, and its refinancing speed is set to match the duration SVB reported. The funding score, break-even and run figures use fixed duration. The deposit value follows Drechsler, Savov, Schnabl and Wang and uses industry averages, not SVB's own pricing. Taxes and loan repricing are left out. The uninsured share of 94% is for 2022 and is reused for 2021.

**Data.** SVB figures come from public filings and the Federal Reserve's review, linked in `data/svb.json` and `data/stress.json`. The Blackstone issuer table is a rounded, anonymised stand-in, because the original is in a copyrighted case. To use your own, pass `--portfolio` a CSV with the columns `issuer`, `face`, `cds_bp` and `recovery`.

**Security.** The app has no login, stores nothing and accepts no uploads, so it only takes values within its sliders. The repository needs no keys. Portfolio files are read locally, limited to 1 MB and 1,000 issuers, and checked before use.

## Background

The analysis began as two team assignments by five students in the course FINA6282, Economics for Finance Practice, based on Harvard Business School cases. The code was written afterwards, with AI assistance. The case texts and team reports are not included.
