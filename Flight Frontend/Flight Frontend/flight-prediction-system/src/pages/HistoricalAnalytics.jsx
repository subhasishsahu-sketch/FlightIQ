import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';

import {
  AlertTriangle,
  Award,
  CalendarDays,
  Clock,
  Loader2,
  Plane,
  Search,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react';

import { fetchAirlineAnalytics } from '../api/flightApi';
import './HistoricalAnalytics.css';

const QUICK_AIRLINE_CODES = ['ALL', 'DL', 'UA', 'AA', 'WN', 'B6', 'AS', 'HA', 'OO'];

function formatDeltaBadge(value, unit = '%', lowerIsBetter = false) {
  const num = Number(value || 0);
  if (Math.abs(num) < 0.01) {
    return { text: `0${unit} vs U.S.`, cls: 'delta-neutral' };
  }
  const sign = num > 0 ? '+' : '';
  const isGood = lowerIsBetter ? num < 0 : num > 0;
  return {
    text: `${sign}${num}${unit} vs U.S.`,
    cls: isGood ? 'delta-good' : 'delta-bad',
  };
}

function getHourBarColor(delayRate) {
  if (delayRate >= 28) return '#ef4444';
  if (delayRate >= 20) return '#f59e0b';
  if (delayRate >= 13) return '#2878f0';
  return '#16a36a';
}

function HistoricalAnalytics({ onAnalyzeRoute }) {
  const [selectedQuery, setSelectedQuery] = useState('ALL');
  const [searchInput, setSearchInput] = useState('');
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [routeMode, setRouteMode] = useState('worst'); // 'worst' | 'best'
  const searchBoxRef = useRef(null);

  const loadAirline = useCallback((query) => {
    setLoading(true);
    setError('');
    fetchAirlineAnalytics(query)
      .then((res) => {
        setData(res);
        setSelectedQuery(res.airline_code || 'ALL');
        setError('');
      })
      .catch((err) => {
        setError(err?.message || `Unable to load analytics for "${query}".`);
      })
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    let active = true;
    fetchAirlineAnalytics('ALL')
      .then((res) => {
        if (!active) return;
        setData(res);
        setSelectedQuery(res.airline_code || 'ALL');
        setError('');
      })
      .catch((err) => {
        if (!active) return;
        setError(err?.message || 'Unable to load airline analytics.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const handleOutside = (e) => {
      if (searchBoxRef.current && !searchBoxRef.current.contains(e.target)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    return () => document.removeEventListener('mousedown', handleOutside);
  }, []);

  const airlinesList = useMemo(() => data?.airlines_list || [], [data]);

  const filteredSuggestions = useMemo(() => {
    const q = searchInput.trim().toLowerCase();
    const allEntry = {
      code: 'ALL',
      name: 'All U.S. Carriers (National Baseline)',
      on_time_rate_pct: null,
      rank_by_ontime: null,
    };
    const combined = [allEntry, ...airlinesList];
    if (!q) return combined;
    return combined.filter(
      (a) =>
        a.code.toLowerCase().includes(q) || a.name.toLowerCase().includes(q)
    );
  }, [airlinesList, searchInput]);

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    const q = searchInput.trim() || 'ALL';
    setDropdownOpen(false);
    loadAirline(q);
  };

  const handleSelectCarrier = (code, displayLabel = '') => {
    setDropdownOpen(false);
    setSearchInput(displayLabel);
    loadAirline(code);
  };

  const dotCauses = data?.dot_causes || [];
  const topCause = dotCauses[0];
  const hourlyProfile = data?.hourly_profile || [];
  const weekdayProfile = data?.weekday_profile || [];
  const monthlyTrend = data?.monthly_trend || [];

  const hourInsights = useMemo(() => {
    const hours = data?.hourly_profile || [];
    const activeHours = hours.filter((h) => h.flight_count >= 50);
    const pool = activeHours.length ? activeHours : hours;
    if (!pool.length) return null;
    const safest = [...pool].sort((a, b) => a.delay_rate_pct - b.delay_rate_pct)[0];
    const riskiest = [...pool].sort((a, b) => b.delay_rate_pct - a.delay_rate_pct)[0];
    return { safest, riskiest };
  }, [data]);

  const weekdayInsights = useMemo(() => {
    const days = data?.weekday_profile || [];
    if (!days.length) return null;
    const best = [...days].sort(
      (a, b) => a.delay_rate_pct - b.delay_rate_pct
    )[0];
    const worst = [...days].sort(
      (a, b) => b.delay_rate_pct - a.delay_rate_pct
    )[0];
    return { best, worst };
  }, [data]);

  const activeRoutes =
    routeMode === 'best' ? data?.best_routes || [] : data?.worst_routes || [];

  const isNational = data?.airline_code === 'ALL';
  const onTimeDelta = formatDeltaBadge(data?.vs_national?.on_time_diff_pct, '%', false);
  const delayMinsDelta = formatDeltaBadge(data?.vs_national?.delay_mins_diff, 'm', true);
  const cancelDelta = formatDeltaBadge(data?.vs_national?.cancel_diff_pct, '%', true);

  return (
    <div className="airline-studio-page">
      {/* 1. TOP HERO SEARCH & CARRIER SELECTOR BAR */}
      <section className="studio-hero">
        <div className="studio-hero-top">
          <div>
            <span className="studio-eyebrow">AIRLINE INTELLIGENCE STUDIO</span>
            <h1>
              {data ? (
                <>
                  {data.airline_name}{' '}
                  <span className="studio-code-tag">{data.airline_code}</span>
                </>
              ) : (
                'Carrier Historical Intelligence'
              )}
            </h1>
            <p>
              Deep-dive carrier performance, DOT delay root causes, hourly risk
              windows, and route reliability benchmarks across U.S. operations.
            </p>
          </div>

          <div className="studio-search-wrap" ref={searchBoxRef}>
            <form className="studio-search-form" onSubmit={handleSearchSubmit}>
              <Search size={17} className="studio-search-icon" />
              <input
                type="text"
                placeholder="Search airline name or IATA (e.g. Delta, DL, UA)..."
                value={searchInput}
                onFocus={() => setDropdownOpen(true)}
                onChange={(e) => {
                  setSearchInput(e.target.value);
                  setDropdownOpen(true);
                }}
              />
              <button type="submit" disabled={loading}>
                {loading ? 'Loading...' : 'Analyze'}
              </button>
            </form>

            {dropdownOpen && (
              <ul className="studio-autocomplete" role="listbox">
                {filteredSuggestions.length === 0 ? (
                  <li className="studio-autocomplete-empty">
                    Press Analyze to search &ldquo;{searchInput}&rdquo;
                  </li>
                ) : (
                  filteredSuggestions.map((item) => (
                    <li
                      key={item.code}
                      role="option"
                      aria-selected={selectedQuery === item.code}
                      className={selectedQuery === item.code ? 'active' : ''}
                      onMouseDown={(e) => {
                        e.preventDefault();
                        handleSelectCarrier(
                          item.code,
                          item.code === 'ALL' ? '' : `${item.name} (${item.code})`
                        );
                      }}
                    >
                      <div>
                        <strong>{item.code}</strong>
                        <span>{item.name}</span>
                      </div>
                      {item.rank_by_ontime && (
                        <small>
                          #{item.rank_by_ontime} • {item.on_time_rate_pct}% on-time
                        </small>
                      )}
                    </li>
                  ))
                )}
              </ul>
            )}
          </div>
        </div>

        {/* Quick-select carrier pills */}
        <div className="studio-pills-row">
          {QUICK_AIRLINE_CODES.map((code) => {
            const match = airlinesList.find((a) => a.code === code);
            const label = code === 'ALL' ? 'All U.S. Carriers' : `${code}${match ? ` • ${match.name.split(' ')[0]}` : ''}`;
            const isActive = selectedQuery === code;
            return (
              <button
                key={code}
                type="button"
                className={`studio-pill ${isActive ? 'active' : ''}`}
                onClick={() =>
                  handleSelectCarrier(
                    code,
                    code === 'ALL' ? '' : match ? `${match.name} (${code})` : code
                  )
                }
              >
                {label}
              </button>
            );
          })}
        </div>
      </section>

      {error && (
        <div className="studio-error-banner" role="alert">
          <AlertTriangle size={17} />
          <span>{error}</span>
        </div>
      )}

      {loading && !data ? (
        <div className="studio-loading-card">
          <Loader2 size={32} className="spin" />
          <h3>Loading Airline Intelligence...</h3>
          <p>Fetching precomputed carrier metrics from FastAPI backend.</p>
        </div>
      ) : (
        data && (
          <>
            {/* 2. CARRIER SCORECARD & BENCHMARK STRIP */}
            <section className="studio-scorecard">
              <div className="scorecard-cell">
                <div className="scorecard-label">
                  <Award size={15} />
                  <span>On-Time Rank</span>
                </div>
                <div className="scorecard-value">
                  <strong>
                    {isNational ? 'Baseline' : `#${data.rank_by_ontime} of 14`}
                  </strong>
                  <span className="scorecard-sub">
                    {data.total_flights.toLocaleString()} flights analyzed
                  </span>
                </div>
              </div>

              <div className="scorecard-cell">
                <div className="scorecard-label">
                  <TrendingUp size={15} />
                  <span>On-Time Rate</span>
                </div>
                <div className="scorecard-value">
                  <strong>{data.on_time_rate_pct}%</strong>
                  {!isNational && (
                    <span className={`scorecard-delta ${onTimeDelta.cls}`}>
                      {onTimeDelta.text}
                    </span>
                  )}
                  {isNational && (
                    <span className="scorecard-sub">U.S. National Average</span>
                  )}
                </div>
              </div>

              <div className="scorecard-cell">
                <div className="scorecard-label">
                  <Clock size={15} />
                  <span>Avg Delay (When Delayed)</span>
                </div>
                <div className="scorecard-value">
                  <strong>{data.avg_delay_when_delayed_mins} min</strong>
                  {!isNational ? (
                    <span className={`scorecard-delta ${delayMinsDelta.cls}`}>
                      {delayMinsDelta.text}
                    </span>
                  ) : (
                    <span className="scorecard-sub">
                      {data.avg_arrival_delay_mins} min overall arrival avg
                    </span>
                  )}
                </div>
              </div>

              <div className="scorecard-cell">
                <div className="scorecard-label">
                  <Plane size={15} />
                  <span>Cancellation Rate</span>
                </div>
                <div className="scorecard-value">
                  <strong>{data.cancellation_rate_pct}%</strong>
                  {!isNational ? (
                    <span className={`scorecard-delta ${cancelDelta.cls}`}>
                      {cancelDelta.text}
                    </span>
                  ) : (
                    <span className="scorecard-sub">
                      {data.delay_rate_pct}% flights delayed ≥15m
                    </span>
                  )}
                </div>
              </div>
            </section>

            {/* 3. MIDDLE 2-COLUMN ANALYTICAL GRID */}
            <section className="studio-grid-2">
              {/* Left: DOT Delay Root Causes */}
              <div className="studio-card">
                <div className="studio-card-header">
                  <div>
                    <h3>Historical DOT Delay Root Causes</h3>
                    <p>
                      Breakdown of delay minutes &amp; share across delayed flights (≥15 min)
                    </p>
                  </div>
                  {topCause && (
                    <span className="studio-spotlight-tag">
                      <ShieldAlert size={13} />
                      #1: {topCause.label} ({topCause.share_pct}%)
                    </span>
                  )}
                </div>

                <div className="causes-stack">
                  {dotCauses.map((cause, idx) => (
                    <div
                      key={cause.key}
                      className={`cause-item ${idx === 0 ? 'top-cause' : ''}`}
                    >
                      <div className="cause-item-head">
                        <span className="cause-name">
                          {idx === 0 && <em>#1</em>}
                          {cause.label}
                        </span>
                        <span className="cause-metrics">
                          <strong>{cause.share_pct}%</strong>
                          <small>{cause.avg_mins.toFixed(1)} mins avg</small>
                        </span>
                      </div>
                      <div className="cause-bar-track">
                        <div
                          className="cause-bar-fill"
                          style={{ width: `${Math.min(100, cause.share_pct)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Right: Time-of-Day Delay Risk (00:00-23:00) */}
              <div className="studio-card">
                <div className="studio-card-header">
                  <div>
                    <h3>Time-of-Day Delay Risk (00:00–23:00)</h3>
                    <p>Percentage of departures delayed ≥15 mins by scheduled departure hour</p>
                  </div>
                  {hourInsights && (
                    <span className="studio-hour-badge">
                      Safest: {hourInsights.safest.label} ({hourInsights.safest.delay_rate_pct}%)
                    </span>
                  )}
                </div>

                <div className="studio-chart-box">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={hourlyProfile}
                      margin={{ top: 10, right: 8, left: -16, bottom: 0 }}
                    >
                      <CartesianGrid strokeDasharray="4 4" vertical={false} stroke="#e9edf4" />
                      <XAxis
                        dataKey="hour"
                        tickFormatter={(h) => `${String(h).padStart(2, '0')}`}
                        axisLine={false}
                        tickLine={false}
                        interval={1}
                        tick={{ fontSize: 11, fill: '#7f8da1' }}
                      />
                      <YAxis
                        axisLine={false}
                        tickLine={false}
                        unit="%"
                        tick={{ fontSize: 11, fill: '#7f8da1' }}
                      />
                      <Tooltip
                        labelFormatter={(h) => `Departure Window: ${String(h).padStart(2, '0')}:00`}
                        formatter={(val, name, item) => [
                          `${val}% (${item.payload.avg_delay_mins}m avg, ${item.payload.flight_count.toLocaleString()} flights)`,
                          'Delay Rate',
                        ]}
                      />
                      <Bar dataKey="delay_rate_pct" radius={[4, 4, 0, 0]}>
                        {hourlyProfile.map((entry) => (
                          <Cell
                            key={entry.hour}
                            fill={getHourBarColor(entry.delay_rate_pct)}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                {hourInsights && (
                  <div className="studio-card-footer-note">
                    <span>
                      Morning sweet spot: <strong>{hourInsights.safest.label}</strong> (
                      {hourInsights.safest.delay_rate_pct}% delayed)
                    </span>
                    <span>
                      Peak risk window: <strong>{hourInsights.riskiest.label}</strong> (
                      {hourInsights.riskiest.delay_rate_pct}% delayed)
                    </span>
                  </div>
                )}
              </div>
            </section>

            {/* 4. BOTTOM 2-COLUMN OPERATIONAL GRID */}
            <section className="studio-grid-2">
              {/* Left: Day-of-Week Reliability + Monthly Seasonality */}
              <div className="studio-card">
                <div className="studio-card-header">
                  <div>
                    <h3>Day-of-Week Reliability (Mon–Sun)</h3>
                    <p>Weekday vs. weekend delay and cancellation exposure</p>
                  </div>
                  {weekdayInsights && (
                    <span className="studio-day-pill">
                      <CalendarDays size={13} />
                      Best: {weekdayInsights.best.label} • Peak: {weekdayInsights.worst.label}
                    </span>
                  )}
                </div>

                <div className="weekday-rows">
                  {weekdayProfile.map((d) => {
                    const isBest = weekdayInsights?.best?.day_of_week === d.day_of_week;
                    const isWorst = weekdayInsights?.worst?.day_of_week === d.day_of_week;
                    return (
                      <div key={d.day_of_week} className="weekday-row">
                        <div className="weekday-label">
                          <strong>{d.label}</strong>
                          {isBest && <span className="day-tag best">Best</span>}
                          {isWorst && <span className="day-tag worst">Worst</span>}
                        </div>

                        <div className="weekday-bar-wrap">
                          <div
                            className={`weekday-bar ${isWorst ? 'bar-worst' : isBest ? 'bar-best' : ''}`}
                            style={{ width: `${Math.min(100, d.delay_rate_pct * 2.2)}%` }}
                          />
                        </div>

                        <div className="weekday-nums">
                          <span>{d.delay_rate_pct}% delayed</span>
                          <small>{d.cancellation_rate_pct}% cancel</small>
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div className="monthly-strip">
                  <div className="monthly-strip-title">Monthly Delay Rate (%)</div>
                  <div className="monthly-pills">
                    {monthlyTrend
                      .filter((m) => m.flight_count > 0)
                      .map((m) => (
                        <div key={m.month} className="month-chip">
                          <span>{m.label}</span>
                          <strong>{m.delay_rate_pct}%</strong>
                        </div>
                      ))}
                  </div>
                </div>
              </div>

              {/* Right: Carrier Route Leaderboard */}
              <div className="studio-card">
                <div className="studio-card-header">
                  <div>
                    <h3>Carrier Route Leaderboard</h3>
                    <p>
                      {routeMode === 'worst'
                        ? 'Top 6 highest-delay routes (min. 50 flights)'
                        : 'Top 6 most reliable routes (min. 50 flights)'}
                    </p>
                  </div>

                  <div className="leaderboard-toggle">
                    <button
                      type="button"
                      className={routeMode === 'worst' ? 'active' : ''}
                      onClick={() => setRouteMode('worst')}
                    >
                      Most Delayed
                    </button>
                    <button
                      type="button"
                      className={routeMode === 'best' ? 'active' : ''}
                      onClick={() => setRouteMode('best')}
                    >
                      Most Reliable
                    </button>
                  </div>
                </div>

                <div className="leaderboard-table-wrap">
                  <table className="leaderboard-table">
                    <thead>
                      <tr>
                        <th>ROUTE</th>
                        <th>VOLUME</th>
                        <th>DELAY RATE</th>
                        <th>AVG DELAY</th>
                        <th>ACTION</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeRoutes.length === 0 ? (
                        <tr>
                          <td colSpan={5} style={{ textAlign: 'center', padding: 20 }}>
                            No qualifying routes found for this carrier.
                          </td>
                        </tr>
                      ) : (
                        activeRoutes.map((r) => (
                          <tr key={`${r.origin}_${r.destination}`}>
                            <td className="lb-route">
                              {r.origin} → {r.destination}
                            </td>
                            <td>{r.flights.toLocaleString()}</td>
                            <td>
                              <span
                                className={`lb-rate-badge ${
                                  routeMode === 'best' ? 'rate-good' : 'rate-warn'
                                }`}
                              >
                                {r.delay_rate_pct}%
                              </span>
                            </td>
                            <td>{r.avg_delay_mins} min</td>
                            <td>
                              {onAnalyzeRoute && (
                                <button
                                  type="button"
                                  className="lb-predict-btn"
                                  onClick={() =>
                                    onAnalyzeRoute({
                                      origin: r.origin,
                                      destination: r.destination,
                                      airline: isNational ? '' : data.airline_code,
                                    })
                                  }
                                >
                                  Predict
                                </button>
                              )}
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          </>
        )
      )}
    </div>
  );
}

export default HistoricalAnalytics;
