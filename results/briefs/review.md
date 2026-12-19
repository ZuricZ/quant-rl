# Brief bank: review sample

## news, vague

- observation, condition uncrowded, train (`507fa0f33485`): An earnings beat that gets shrugged off on the day can still pay out well afterward, especially when few institutions own the name.
- observation, condition uncrowded, train (`12bd9d17fb17`): Watch what happens after results come in far from consensus: the repricing rarely finishes in one session, and under-owned shares keep trending in the same direction.
- pm_note, condition None, train (`ce1b98d4c9fd`): Consider whether the market's underreaction to earnings is systematic. After a forecast revision or a reported surprise, prices tend to keep trending the same way, and I want to know what drives that persistence.

## news, middle

- abstract, condition None, train (`df5278a3d5a3`): We study whether underreaction to earnings announcements persists after firms report unexpected results. Sorting stocks on earnings_surprise, the paper documents a post-announcement return spread concentrated among firms with low volume, pointing to limited investor processing capacity as the driver.
- observation, condition None, train (`22966c4a75df`): Strategists tracking post-earnings behavior notice that stocks with weak earnings_surprise tend to slide steadily rather than gap down once, which suggests investors underreact to bad news.
- observation, condition None, train (`f14a7b90b705`): A positive earnings_surprise rarely gets fully priced on announcement day. Look for a slow grind higher in the stock in the sessions that follow, especially when few analysts have updated their models.

## news, concrete

- abstract, condition uncrowded, eval (`f9de04d92457`): Stocks are sorted into quintiles on earnings_surprise at each rebalancing date, with returns value-weighted and orthogonalised against market_cap and industry. The slow-adjustment effect is confined to firms with thin short_interest, and shows little evidence among heavily traded names where volume is high.
- follow_up, condition uncrowded, eval (`01c7b92ba6a0`): Sorting on volume first was too noisy. Try a two-way sort that selects low short_interest names first, scores earnings_surprise within each bucket, and scales exposure by the trailing volatility of ret over 20.
- abstract, condition low_attention, train (`aa1d90e0972c`): Earnings surprises in earnings_surprise predict continued price drift when news is absorbed slowly. We standardise the surprise over a 20 lookback, winsorise extremes, residualise against market_cap, and average the result with analyst_revisions into a composite score.

## value, vague

- observation, condition None, train (`626b76143173`): Low price relative to cash flow is a quiet signal; across extended stretches, such shares have tended to outpace pricier peers as valuations converge.
- abstract, condition None, train (`3087a8bd217b`): Behavioral and structural frictions may keep prices away from intrinsic worth for extended stretches. We develop a theoretical account in which limited arbitrage capacity lets low-valuation stocks remain cheap, generating a premium for investors willing to hold them. The framework highlights why the value premium persists despite its wide recognition.
- follow_up, condition None, eval (`911ad47243c9`): Since cheapness alone faded, try separating value traps from genuine bargains by asking whether a low price reflects a temporary setback or a permanent decline in profits.

## value, middle

- abstract, condition None, train (`ae24e8bce376`): The value premium is not uniform across sectors or firm sizes. We find it concentrated within each industry and among smaller firms by market_cap, where information frictions and trading costs are most severe.
- observation, condition None, train (`592d67f0c46b`): Value works as a slow convergence story, so demand persistence rather than a single spike in excess ret. Split the sample by industry to see whether cheapness pays everywhere or only in a few sectors.
- pm_note, condition None, train (`91ef0093cd8e`): Start by sorting the universe on book_to_price within each industry, so we are not just buying sectors that look cheap for structural reasons. Then check whether the spread in ret survives once we control for market_cap.

## value, concrete

- follow_up, condition None, eval (`6df011fa5c1d`): Regress book_to_price on market_cap cross-sectionally each period and use the residual as the signal. This removes the small-cap tilt that may have been driving the raw spread's poor results.
- follow_up, condition None, train (`35b0df0b0d72`): Cheapness in one sector often just reflects that sector's pricing. Z-score book_to_price within each industry over the past 20, then average the scores so the signal compares firms only against their peers.
- observation, condition None, train (`3343b67c4a7a`): Winsorise book_to_price within each industry before ranking, since raw book-to-price and earnings yield ratios are dominated by a few extreme balance sheets.

## reversal, vague

- abstract, condition crowded, train (`cdf5ae2bd7d9`): Trading pressure, not information, appears to drive a notable share of return reversals at very short horizons. Securities that rallied without news tend to surrender part of that gain, while those that sank without cause partly recover. Crowded ownership and elevated short interest magnify these reversals, suggesting that forced selling and covering temporarily push prices away from fundamentals.
- abstract, condition None, train (`5feecb55e431`): We argue that much of the short-run reversal in equity returns reflects transitory liquidity shocks rather than information. Intermediaries who absorb forced selling push prices away from fundamentals, and the mispricing corrects as that pressure dissipates.
- observation, condition high_attention, train (`00f0c5535f0e`): Stocks that sold off on heavy selling without any clear news often recover some ground soon after, as the forced flows exhaust themselves.

## reversal, middle

- abstract, condition None, eval (`f305f4644678`): We study whether price moves unaccompanied by news reverse as liquidity providers absorb transient order imbalances. Using ret alongside volume to separate news-driven from flow-driven moves, we document that recent extreme performers partially retrace in subsequent trading.
- pm_note, condition crowded, eval (`2130b1d039fb`): Can you rerun the reversal test within each industry separately? I suspect pressure-driven moves in crowded groups snap back harder, and I want to know whether that survives once market_cap is controlled for.
- observation, condition high_attention, eval (`321db667e49c`): Traders who fade headline-free moves find the reversal concentrated in liquid tickers, so sort the sample by market_cap before trusting any signal.

## reversal, concrete

- follow_up, condition high_attention, train (`8cb35d0735b8`): Earlier, sector rotation swamped the reversal signal. Subtract each industry average ret over 20 from every stock before ranking, so the score reflects stock-specific trading pressure rather than group moves.
- follow_up, condition crowded, train (`8f1f120d65a6`): Check whether the bounce is compensation for liquidity provision: sort on 20 returns, scale positions by volume-based price impact, and confirm the result holds after excluding the smallest market_cap group.
- pm_note, condition crowded, train (`87863f05d339`): Make the reversal bet bigger where short_interest is high and smaller where it's low. Winsorise the score before z-scoring it, because a few extreme moves can dominate the ranking.

## factor_momentum, vague

- abstract, condition None, train (`32d28b3b0b99`): Recent winners among factor returns, whether defined by industry or size, tend to persist and generate a spread in expected returns across stocks. The evidence suggests that factor-level trends carry information beyond individual stock momentum.
- observation, condition None, train (`5234da7fdf85`): Small-cap groups that have been on a tear tend to stay ahead longer than many expect, rewarding investors who ride the trend instead of fighting it.
- abstract, condition None, train (`e71a932ae8d3`): Our analysis explores whether aggregate factor momentum reflects gradual diffusion of information across industries. Stocks with exposure to recently strong common factors subsequently deliver superior returns.

## factor_momentum, middle

- abstract, condition None, eval (`090cbfe0b3e8`): This paper tests whether the persistence of factor returns extends to industry and market_cap portfolios. Stocks whose loadings tilt toward recently outperforming groups earn higher average returns in the following period, a result robust across subperiods.
- observation, condition None, train (`82bcbf26c217`): Sort stocks by their exposure to the factor that has recently performed best. The high-exposure names frequently keep beating the rest, so the trade is to hold what the factor is rewarding.
- abstract, condition None, train (`1aa9a6da480c`): Our evidence suggests that factor exposures themselves exhibit momentum, so funds and stocks tilted toward recently successful factors earn excess returns afterward. We propose a decomposition that separates industry, size, and style components using ret data.

## factor_momentum, concrete

- pm_note, condition None, train (`f50b00dec4c6`): Stack industry and size momentum together. Standardise each group's ret over 20 cross-sectionally, sum the two z-scores, and cap single-name exposure.
- pm_note, condition None, train (`748949f62c92`): Scale the long-short book by the cross-sectional dispersion of group ret over 20. Cut gross exposure when industries move together, since persistence tends to weaken in crowded regimes.
- observation, condition None, train (`8bec91367536`): Strategist's view: rank industries by cumulative ret over the past 20 and tilt toward the leaders, neutralising exposure to market_cap so the bet isn't a disguised small-cap call.
