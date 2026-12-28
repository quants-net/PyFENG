import numpy as np
import scipy.stats as spst
import mathpf
import warnings

from .opt_abc import OptABC, OptAnalyticABC
from .params import BsmParams
from .util import MathConsts
from .disthelper import DistLognormal

class Bsm(BsmParams, OptAnalyticABC):
    """
    Black-Scholes-Merton (BSM) model for option pricing.

    Underlying price is assumed to follow a geometric Brownian motion.

    Examples:
        >>> import numpy as np
        >>> import pyfeng as pf
        >>> m = pf.Bsm(sigma=0.2, intr=0.05, divr=0.1)
        >>> m.price(np.arange(80, 121, 10), 100, 1.2)
        array([15.71361973,  9.69250803,  5.52948546,  2.94558338,  1.48139131])
        >>> sigma = np.array([0.2, 0.3, 0.5])[:, None]
        >>> m = pf.Bsm(sigma, intr=0.05, divr=0.1) # sigma in axis=0
        >>> m.price(np.array([90, 100, 110]), 100, 1.2, cp=np.array([-1,1,1]))
        array([[ 5.75927238,  5.52948546,  2.94558338],
               [ 9.4592961 ,  9.3881245 ,  6.45745004],
               [16.812035  , 17.10541288, 14.10354768]])
    """

    @staticmethod
    def price_formula(strike, spot, sigma, texp, cp=1, intr=0.0, divr=0.0, is_fwd=False):
        """
        Black-Scholes-Merton model call/put option pricing formula (static method)

        Args:
            strike: strike price
            spot: spot (or forward)
            sigma: model volatility
            texp: time to expiry
            cp: 1/-1 for call/put option
            intr: interest rate (domestic interest rate)
            divr: dividend/convenience yield (foreign interest rate)
            is_fwd: if True, treat `spot` as forward price. False by default.

        Returns:
            Vanilla option price
        """
        disc_fac = np.exp(-texp*intr)
        fwd = spot*(1.0 if is_fwd else np.exp(-texp*divr)/disc_fac)

        sigma_std = np.maximum(sigma*np.sqrt(texp), np.finfo(float).eps)

        # don't directly compute d1 just in case sigma_std is infty
        d1 = np.log(fwd/strike)/sigma_std
        d2 = d1 - 0.5*sigma_std
        d1 += 0.5*sigma_std

        price = fwd*spst.norm._cdf(cp*d1) - strike*spst.norm._cdf(cp*d2)
        price *= cp*disc_fac
        return price

    @staticmethod
    def d1sigma(d1, logk):
        sig = np.sqrt(d1**2 + 2*logk) + np.abs(d1)
        np.divide(2*logk, sig, out=sig, where=d1 < 0.)
        return sig

    @staticmethod
    def price_std(sigma, logk, theta=1, type=1):
        """
        Price (ratio) for standardized parameters

        type=0: Price
            Option Price = N(d1) - k N(d2) = n(d1) * [R(-d1) - R(-d2)]
        where R(x) = N(-x)/n(x) is Mills ratio

        type=1: Price-to-vega ratio
            Option Price / Vega = [N(d1) - k N(d2)]/n(d1) = R(-d1) - R(-d2) for theta = 1
            (1 - Option Price) / Vega = [1 - N(d1) + k N(d2)]/n(d1) = R(d1) + R(-d2) for theta = -1

        type=-1: Vega = n(d1)

        type=2: Price-to-delta ratio
            Option Price / Delta = [N(d1) - k N(d2)]/N(d1) = 1 - R(-d2)/R(-d1)

        These values are used in calculating upper/lower bound of IV in Choi et al. (2025)

        Args:
            sigma: volatility
            logk: log strike
            theta: -1 for complementary price. +1 by default
            type: 0 for price, 1 for price-to-vega (default), -1 for vega, 2 for price-to-delta

        References:
            Choi J, Huh J, and Su N (2025) Tighter "Uniform Bounds for Black-Scholes Implied Volatility" and the applications to root-finding

        Returns:
            scaled price (ratio) value
        """
        # m0 = logk/sigma (as in bsiv.py); computed carefully since sigma may be 0/inf
        # and logk = sigma = 0 is the ATM case.  d1 = -m0 + sigma/2,  d2 = -m0 - sigma/2.
        sh = np.broadcast_shapes(np.shape(logk), np.shape(sigma))
        sigma = np.broadcast_to(sigma, shape=sh)
        m0 = np.full(sh, fill_value=logk, dtype=float)
        np.divide(m0, sigma, out=m0, where=(m0 != 0.0))

        if type == -1:
            return spst.norm._pdf(-m0 + sigma/2.)

        R_left = mathpf.millsratio(theta * (m0 - 0.5*sigma))     # R(-d1) for theta=1
        rv = R_left - theta*mathpf.millsratio(m0 + 0.5*sigma)    # - R(-d2)

        ## Small sigma: R(m0-t) - R(m0+t) cancels -> Taylor in sigma (R'''-seeded; cf. bsiv.p2v_sig).
        ## The cutoff sigma < 0.037*(1.25 + m0) balances the Taylor truncation against the direct-
        ## difference cancellation; outside it the direct R_left - R_right (above) is accurate.  (The
        ## deep-OTM 1/(x^2+3) asymptotic branch of p2v_sig is omitted -- the Taylor covers all m0.)
        idx = (sigma > 0.0) & (theta > 0) & (sigma < 3.7e-2*(1.25 + m0))
        if np.any(idx):
            sig = sigma[idx]
            m0i = m0[idx]
            m0sq = m0i*m0i
            # [R(m0-t) - R(m0+t)]/sigma = -R'(m0) + sigma^2/24*(-R''') + ... ,  t = sigma/2.  Seed
            # -R'''(m0) directly (cancellation-free), DESCEND to -R'(m0) = (-R'''(m0)+1)/(m0^2+3),
            # then ASCEND to -R^(5), -R^(7) via R^(2k+1) = (x^2+4k-1) R^(2k-1) - (2k-1)(2k-2) R^(2k-3).
            Rx_d3 = mathpf.millsratio_d3(m0i)               # -R'''(m0)
            Rx_d1 = (Rx_d3 + 1.0) / (m0sq + 3.0)            # -R'(m0)
            Rx_d5 = (m0sq + 7.0)*Rx_d3 - 6.0*Rx_d1          # -R^(5)(m0)
            Rx_d7 = (m0sq + 11.0)*Rx_d5 - 20.0*Rx_d3        # -R^(7)(m0)
            s2 = sig*sig
            rv[idx] = sig*(Rx_d1 + s2*(Rx_d3/24.0 + s2*(Rx_d5/1920.0 + s2*Rx_d7/322560.0)))

        if type == 0:  # price
            rv *= spst.norm._pdf(-m0 + sigma/2.)
        elif type == 2:  # price-to-delta
            rv /= R_left

        return rv

    def vega(self, strike, spot, texp, cp=1):

        fwd, df, _ = self._fwd_df_divf(spot, texp)

        sigma_std = np.maximum(self.sigma*np.sqrt(texp), np.finfo(float).eps)
        d1 = np.log(fwd/strike)/sigma_std
        d1 += 0.5*sigma_std

        # formula according to wikipedia
        vega = df*fwd*spst.norm._pdf(d1)*np.sqrt(texp)
        return vega

    def vega_d2(self, strike, spot, texp, cp=1):
        """
        Second derivative w.r.t. sigma.

        Args:
            strike:
            spot:
            texp:
            cp:

        Returns:

        """
        fwd, df, _ = self._fwd_df_divf(spot, texp)

        sigma_std = np.maximum(self.sigma*np.sqrt(texp), np.finfo(float).eps)
        d1 = np.log(fwd/strike)/sigma_std
        d2 = d1 - 0.5*sigma_std
        d1 += 0.5*sigma_std

        # formula according to wikipedia
        vega_d2 = df*fwd*spst.norm._pdf(d1)*np.sqrt(texp) * d1*d2/sigma_std
        return vega_d2


    def var_d2(self, strike, spot, texp, cp=1):
        """
        2nd derivative w.r.t. variance (=sigma^2)
        Eq. (9) in Hull & White (1987)

        Args:
            strike: strike price
            spot: spot (or forward)
            texp: time to expiry
            cp: 1/-1 for call/put option

        Returns: d^2 price / d var^2

        References:
            - Hull J, White A (1987) The Pricing of Options on Assets with Stochastic Volatilities. The Journal of Finance 42:281–300. https://doi.org/10.1111/j.1540-6261.1987.tb02568.x
        """
        fwd, df, _ = self._fwd_df_divf(spot, texp)

        sigma_std = np.maximum(self.sigma*np.sqrt(texp), np.finfo(float).eps)
        d1 = np.log(fwd/strike)/sigma_std
        d2 = d1 - 0.5*sigma_std
        d1 += 0.5*sigma_std

        risk = df*spot*np.sqrt(texp)*spst.norm._pdf(d1)*(d1*d2 - 1)/(4*self.sigma**3)

        return risk

    def var_d3(self, strike, spot, texp, cp=1):
        """
        3rd derivative w.r.t. variance (=sigma^2)
        Eq. (9) in Hull & White (1987)

        Args:
            strike: strike price
            spot: spot (or forward)
            texp: time to expiry
            cp: 1/-1 for call/put option

        Returns: d^3 price / d var^3

        References:
            - Hull J, White A (1987) The Pricing of Options on Assets with Stochastic Volatilities. The Journal of Finance 42:281–300. https://doi.org/10.1111/j.1540-6261.1987.tb02568.x
        """
        fwd, df, _ = self._fwd_df_divf(spot, texp)

        sigma_std = np.maximum(self.sigma*np.sqrt(texp), np.finfo(float).eps)
        d1 = np.log(fwd/strike)/sigma_std
        d2 = d1 - 0.5*sigma_std
        d1 += 0.5*sigma_std

        risk = df*spot*np.sqrt(texp)*spst.norm._pdf(d1)*((d1*d2 - 1)*(d1*d2 - 3) - (d1**2 + d2**2))/(8*self.sigma**5)

        return risk

    def delta(self, strike, spot, texp, cp=1):

        fwd, df, divf = self._fwd_df_divf(spot, texp)

        sigma_std = np.maximum(self.sigma*np.sqrt(texp), np.finfo(float).eps)
        d1 = np.log(fwd/strike)/sigma_std
        d1 += 0.5*sigma_std

        delta = cp*spst.norm._cdf(cp*d1)  # formula according to wikipedia
        delta *= df if self.is_fwd else divf
        return delta

    def cdf(self, strike, spot, texp, cp=1):

        fwd, df, divf = self._fwd_df_divf(spot, texp)

        sigma_std = np.maximum(self.sigma*np.sqrt(texp), np.finfo(float).eps)
        d2 = np.log(fwd/strike)/sigma_std
        d2 -= 0.5*sigma_std
        cdf = spst.norm._cdf(cp*d2)  # formula according to wikipedia
        return cdf

    def gamma(self, strike, spot, texp, cp=1):

        fwd, df, divf = self._fwd_df_divf(spot, texp)

        sigma_std = np.maximum(self.sigma*np.sqrt(texp), 100*np.finfo(float).eps)
        d1 = np.log(fwd/strike)/sigma_std
        d1 += 0.5*sigma_std

        gamma = df*spst.norm._pdf(d1)/fwd/sigma_std  # formula according to wikipedia
        if not self.is_fwd:
            gamma *= (divf/df)**2
        return gamma

    def theta(self, strike, spot, texp, cp=1):
        """
        BSM option theta (∂C/∂t, calendar-time convention; negative for long calls).

        C depends on σ and T only through σ√T, so ∂C/∂T = σ/(2T)·𝒱 (at fixed F₀), giving

            Θ = r·C − (r−q)·S·Δ − σ/(2T)·𝒱

        where the drift term (r−q)·S·Δ is zero when is_fwd=True (F₀ is held fixed).
        """
        drift = 0.0 if self.is_fwd else (self.intr - self.divr) * spot * self.delta(strike, spot, texp, cp)
        return self.intr * self.price(strike, spot, texp, cp) \
               - drift \
               - self.sigma / (2 * texp) * self.vega(strike, spot, texp, cp)

    def impvol(self, price, strike, spot, texp, cp=1, setval=False, n_iter=8):
        """
        BSM implied volatility via Newton's method in log-price space.

        Converges in ~4 iterations for typical inputs.  The initial guess is
        the tight lower bound from Choi, Huh & Su (2025).

        Args:
            price: option price
            strike: strike price
            spot: spot (or forward) price
            texp: time to expiry
            cp: 1/-1 for call/put option
            setval: if True, sets self.sigma to the solved implied volatility
            n_iter: maximum Newton iterations (default 8; rarely needs more than 5)

        References:
            Choi J, Huh J, and Su N (2025) Tighter Uniform Bounds for
            Black-Scholes Implied Volatility and the applications to root-finding.

        Returns:
            implied volatility
        """

        fwd, df, _ = self._fwd_df_divf(spot, texp)

        # standardized strike and price
        kk = strike/fwd
        np.reciprocal(kk, out=kk, where=kk < 1.)
        p = (price/df - np.fmax(cp*(fwd - strike), 0.0)) / np.fmin(fwd, strike)

        # Exclude option price out of bound
        # ind_solve can be scalar or array. scalar can be fine in np.abs(p_err[ind_solve])
        logk, p = np.broadcast_arrays(np.log(kk), p)

        sigma = np.where(
            (logk == 0.) & (p < 1e-4),
            MathConsts.M_SQRT2PI * p * (1.0 + np.pi * p**2 / 12.),
            self.d1sigma(spst.norm._ppf(p*(kk+p)/(2*p+(kk-1.))), logk)  # Lower bound from the paper
        )

        log_p_2pi = np.log(p) + MathConsts.M_LN2PI_2  # 0.5*np.log(2*np.pi)

        for k in range(n_iter):
            pv = self.price_std(sigma, logk, type=1)  # price-to-vega ratio
            d1 = np.where(logk == 0., 0., -logk/sigma) + 0.5*sigma
            p_log_err = -0.5*d1**2 + np.log(pv) - log_p_2pi
            p_log_err_max = np.amax(np.abs(p_log_err))
            if p_log_err_max < self.IMPVOL_TOL:
                break
            sigma -= p_log_err * pv

        if p_log_err_max >= self.IMPVOL_TOL:
            warn_msg = f"impvol_newton did not converged within {k} iterations: max log error = {p_log_err_max}"
            warnings.warn(warn_msg, Warning)

        sigma /= np.sqrt(texp)

        if sigma.ndim == 0:
            sigma = sigma.item()

        if setval:
            self.sigma = sigma

        return sigma

    def vol_smile(self, strike, spot, texp, cp=None, model="bsm"):
        """
        Equivalent volatility smile for a given model

        Args:
            strike: strike price
            spot: spot price
            texp: time to expiry
            cp: 1/-1 for call/put option. If None, OTM convention is used.
            model: {'bsm' (default), 'norm-approx', 'norm-grunspan', 'norm'}

        Returns:
            volatility smile under the specified model
        """
        if model is None:
            model = self._smile_model
        if model.lower() == "bsm":
            return np.full(np.broadcast_shapes(np.shape(strike), np.shape(spot), np.shape(texp)), self.sigma)
        elif model.lower() in ("norm-approx", "norm-grunspan"):
            fwd, _, _ = self._fwd_df_divf(spot, texp)
            kk = strike/fwd
            lnk = np.log(kk)
            if model.lower() == "norm-approx":
                return self.sigma * fwd * np.sqrt(kk) * (1 + lnk**2/24) / (1 + self.sigma**2*texp/24)
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    term1 = np.where(np.fabs(lnk) > 1e-8, (kk - 1)/lnk, 2/(3 - kk))
                    term2 = np.where(np.fabs(lnk) > 1e-8, (np.log(term1) - lnk/2)/lnk**2, 1/24)
                return self.sigma*fwd*term1*(1 - term2*self.sigma**2*texp)
        else:
            return super().vol_smile(strike, spot, texp, cp=cp, model=model)

    def _price_suboptimal(self, strike, spot, texp, cp=1, strike2=None):
        strike2 = strike if strike2 is None else strike2
        fwd, df, _ = self._fwd_df_divf(spot, texp)

        sigma_std = np.maximum(self.sigma*np.sqrt(texp), np.finfo(float).eps)
        d1 = np.log(fwd/strike2)/sigma_std
        d2 = d1 - 0.5*sigma_std
        d1 += 0.5*sigma_std

        price = fwd*spst.norm._cdf(cp*d1) - strike*spst.norm._cdf(cp*d2)
        price *= cp*df
        return price

    def _barrier_params(self, barrier, spot):
        """
        Parameters used for barrier option pricing

        Args:
            barrier: barrier price
            spot: spot price

        Returns:
            barrier option pricing parameters (psi, spot_mirror)
        """
        psi = np.power(
            barrier/spot, 2*(self.intr - self.divr)/self.sigma**2 - 1
        )
        spot_reflected = barrier**2/spot
        return psi, spot_reflected

    def price_barrier(self, strike, barrier, spot, texp, cp=1, io=-1):
        """
        Barrier option price under the BSM model

        Args:
            strike: strike price
            barrier: knock-in/out barrier price
            spot: spot price
            texp: time to expiry
            cp: 1/-1 for call/put option
            io: +1 for knock-in, -1 for knock-out

        Returns:
            Barrier option price
        """

        psi, spot_reflected = self._barrier_params(barrier, spot)

        """
        `mirror_sign` is +1/-1 if call/put remains same/flipped in the reflection principle
        +1 if (barrier < spot AND call) or (barrier > spot AND put), -1 otherwise
        """
        mirror_sign = np.where(barrier < spot, 1, -1)*cp
        """
        This is a trick to handle a trivial case:
        Knock-out call with spot < strike < barrier is worth zero.
        Knock-out put with barrier < strike < spot is worth zero.
        Without explicit adjustment, Knock-out price is negative, Knock-in price is higher than vanilla.
        In both scenario (mirror_sign = -1), we set strike = barrier, which will do the adjustment.
        """
        barrier = np.where(
            mirror_sign > 0, barrier, cp*np.maximum(cp*strike, cp*barrier)
        )

        p_euro1 = np.where(
            mirror_sign > 0,
            0,
            self._price_suboptimal(strike, spot, texp, cp=cp, strike2=barrier),
        )

        p_euro2 = self._price_suboptimal(
            strike, spot_reflected, texp, cp=mirror_sign*cp
        )
        p_euro2 -= np.where(
            mirror_sign > 0,
            0,
            self._price_suboptimal(
                strike, spot_reflected, texp, cp=mirror_sign*cp, strike2=barrier
            ),
        )

        p = p_euro1 + psi*p_euro2  # knock-in price
        p = np.where(
            io > 0,
            p,  # knock-in type
            self._price_suboptimal(strike, spot, texp, cp=cp) - p,
        )

        return p

    def logp_mgf(self, uu, texp):
        """
        MGF of log(S_T / F) under the BSM model.

            M(u) = exp(-½ σ² T · u(1 - u))

        Args:
            uu: MGF argument (scalar or array, real or complex).
            texp: time to expiry.

        Returns:
            MGF values with the same shape as ``uu``.
        """
        return np.exp(-0.5 * self.sigma**2 * texp * uu * (1.0 - uu))

    def price_vsk(self, texp=1):
        """
        Variance, skewness, and ex-kurtosis. Assume mean=1.

        Args:
            texp: time-to-expiry

        Returns:
            (variance, skewness, and ex-kurtosis)
        """
        _, var, skew, exkurt = DistLognormal(sig=self.sigma * np.sqrt(texp)).mvsk()
        return var, skew, exkurt


class BsmDisp(Bsm):
    """
    Displaced Black-Scholes-Merton model for option pricing. Displaced price,

        D(F_t) = beta*F_t + (1-beta)*A

    is assumed to follow a geometric Brownian motion with volatility `beta*sigma`.

    Examples:
        >>> import numpy as np
        >>> import pyfeng as pf
        >>> m = pf.BsmDisp(sigma=0.2, beta=0.5, pivot=100, intr=0.05, divr=0.1)
        >>> m.price(np.arange(80, 121, 10), 100, 1.2)
        array([15.9543935 ,  9.7886658 ,  5.4274197 ,  2.71430505,  1.22740381])
        >>> beta = np.array([0.2, 0.6, 1])[:, None]
        >>> m = pf.BsmDisp(0.2, beta=beta, pivot=100) # beta in axis=0
        >>> m.vol_smile(np.arange(80, 121, 10), 100, 1.2)
        array([[0.21915778, 0.20904587, 0.20038559, 0.19286293, 0.18625174],
               [0.20977955, 0.20461468, 0.20025691, 0.19652101, 0.19327567],
               [0.2       , 0.2       , 0.2       , 0.2       , 0.2       ]])
    """

    model_type = "BsmDisp"

    beta = 1  # equivalent to Black-Scholes
    pivot = 0
    sigma_disp = None

    # _m_bsm = None

    def __init__(self, sigma, beta=1, pivot=0, *args, **kwargs):
        """
        Args:
            sigma: model volatility
            beta: beta. 1 by default
            pivot: A. 0 by default
            intr: interest rate (domestic interest rate)
            divr: dividend/convenience yield (foreign interest rate)
            is_fwd: if True, treat `spot` as forward price. False by default.
        """
        self.pivot = pivot
        self.beta = beta
        # self._m_bsm = Bsm(sigma=beta*sigma, *args, **kwargs)
        super().__init__(sigma, *args, **kwargs)

    @property
    def sigma(self):
        return self.sigma_disp * self.beta

    @sigma.setter
    def sigma(self, sigma):
        self.sigma_disp = sigma

    def disp_spot(self, spot):
        """
        Displaced spot

        Args:
            spot: spot (or forward) price

        Returns:
            Displaced spot
        """
        return self.beta*spot + (1 - self.beta)*self.pivot

    def disp_strike(self, strike, texp):
        """
        Displaced strike

        Args:
            strike: strike price
            texp: time to expiry

        Returns:
            Displaced strike
        """
        return self.beta*strike + (1 - self.beta)*self.forward(self.pivot, texp)

    def price(self, strike, spot, texp, cp=1):
        spot = self.disp_spot(spot)
        strike = self.disp_strike(strike, texp)
        return (1/self.beta)*super().price(strike, spot, texp, cp=cp)

    def delta(self, strike, spot, texp, cp=1):
        spot = self.disp_spot(spot)
        strike = self.disp_strike(strike, texp)
        return super().delta(strike, spot, texp, cp=cp)

    def cdf(self, strike, spot, texp, cp=1):
        spot = self.disp_spot(spot)
        strike = self.disp_strike(strike, texp)
        return super().cdf(strike, spot, texp, cp=cp)

    def vega(self, strike, spot, texp, cp=1):
        spot = self.disp_spot(spot)
        strike = self.disp_strike(strike, texp)
        return super().vega(strike, spot, texp, cp=cp)

    def gamma(self, strike, spot, texp, cp=1):
        # need to mutiply beta because of (beta*sigma) appearing in the denominator of the bsm gamma
        spot = self.disp_spot(spot)
        strike = self.disp_strike(strike, texp)
        return self.beta*super().gamma(strike, spot, texp, cp=cp)

    def theta(self, strike, spot, texp, cp=1):
        """
        Displaced BSM option theta (∂C/∂t, same convention as `Bsm.theta`):

            Θ = q·C − (r−q)·cp·K·e^(−rT)·N(cp·d₂) − σ/(2T)·𝒱

        or Θ = r·C − σ/(2T)·𝒱 when is_fwd=True (F₀ is held fixed).

        `Bsm.theta` can't be reused: it holds the displaced strike fixed, although it depends on T,
        and it calls `self.price`, `self.delta` and `self.vega`, which would displace the inputs twice.
        """
        carry, drift = (self.intr, 0.0) if self.is_fwd else (self.divr, self.intr - self.divr)
        return carry * self.price(strike, spot, texp, cp) \
               - drift * cp * strike * np.exp(-self.intr*texp) * self.cdf(strike, spot, texp, cp) \
               - self.sigma_disp / (2 * texp) * self.vega(strike, spot, texp, cp)

    def impvol(self, price_in, strike, spot, texp, cp=1, setval=False):
        spot = self.disp_spot(spot)
        strike = self.disp_strike(strike, texp)
        sigma = (1/self.beta)*super().impvol(
            self.beta*price_in, strike, spot, texp, cp=cp, setval=False
        )
        if setval:
            self.sigma = sigma
        return sigma

    def vol_smile(self, strike, spot, texp, cp=None, model=None):
        """
        Equivalent volatility smile for a given model

        Args:
            strike: strike price
            spot: spot price
            texp: time to expiry
            cp: 1/-1 for call/put option
            model: {'bsm', 'norm', 'bsm-approx', 'norm-approx'}

        Returns:
            volatility smile under the specified model
        """
        if model is None:
            model = self._smile_model
        if model.lower() == "norm-approx":
            fwdd = self.forward(self.disp_spot(spot), texp)
            kkd = self.disp_strike(strike, texp)/fwdd
            lnkd = np.log(kkd)
            # self.sigma actually means self.beta * self._sigma
            vol = self.sigma_disp * fwdd * np.sqrt(kkd) * (1 + lnkd**2/24) / (1 + self.sigma**2*texp/24)
        elif model.lower() == "bsm-approx":
            fwd = self.forward(spot, texp)
            kk = strike/fwd
            lnk = np.log(kk)

            fwdd = self.forward(self.disp_spot(spot), texp)
            kkd = self.disp_strike(strike, texp)/fwdd
            lnkd = np.log(kkd)

            # self.sigma actually means self.beta * self.sigma_disp
            vol = self.sigma_disp*(fwdd/fwd)*np.sqrt(kkd/kk)
            vol *= (1 + lnkd**2/24) / (1 + lnk**2/24) * (1 + vol**2*texp/24) / (1 + self.sigma**2*texp/24)
        else:
            # Skip Bsm.vol_smile's flat-sigma shortcut; go straight to the generic price-inversion
            vol = super(Bsm, self).vol_smile(strike, spot, texp, cp=cp, model=model)

        return vol

    def price_barrier(self, strike, barrier, spot, texp, *args, **kwargs):
        return (1/self.beta)*super().price_barrier(
            self.disp_strike(strike, texp), self.disp_strike(barrier, texp), self.disp_spot(spot), texp, *args, **kwargs
        )

    def price_vsk(self, texp=1):
        var, skew, exkurt = super().price_vsk(texp)
        return var / self.beta, skew / self.beta**3, exkurt / self.beta**4
