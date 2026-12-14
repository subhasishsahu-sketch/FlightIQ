import { useCallback, useEffect, useMemo, useState } from 'react';

import {
  LayoutDashboard,
  Plane,
  Clock,
  CalendarDays,
  Map,
  BarChart3,
  Settings,
  Bell,
  Search,
  ArrowUpRight,
  Menu,
  CloudSun,
  Activity,
  CircleCheck,
  AlertTriangle,
  XCircle,
  RefreshCw,
} from 'lucide-react';

import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';

import FlightDataInput from './pages/FlightDataInput';
import HistoricalAnalytics from './pages/HistoricalAnalytics';
import DelayPrediction from './pages/DelayPrediction';
import CancellationPrediction from './pages/CancellationPrediction';
import RouteAnalytics from './pages/RouteAnalytics';
import { API_BASE_URL, fetchAnalytics, fetchHealth } from './api/flightApi';

import './App.css';

const navigation = [
  { name: 'Dashboard', icon: LayoutDashboard },
  { name: 'Flight Data Input', icon: Plane },
  { name: 'Historical Analytics', icon: BarChart3 },
  { name: 'Delay Prediction', icon: Clock },
  { name: 'Cancellation Prediction', icon: XCircle },
  { name: 'Route Analytics', icon: Map },
];

function App() {
  const [activePage, setActivePage] = useState('Dashboard');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [backendHealth, setBackendHealth] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [analyticsLoading, setAnalyticsLoading] = useState(true);
  const [analyticsError, setAnalyticsError] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [prefillRoute, setPrefillRoute] = useState(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [notificationsOpen, setNotificationsOpen] = useState(false);

  const fetchBackendState = useCallback(() => {
    fetchHealth()
      .then((data) => setBackendHealth(data))
      .catch(() => setBackendHealth({ status: 'offline' }));

    fetchAnalytics()
      .then((data) => {
        setAnalytics(data);
        setAnalyticsError('');
      })
      .catch((err) => {
        setAnalyticsError(
          err?.message || 'Unable to load dataset analytics from FastAPI backend.'
        );
      })
      .finally(() => setAnalyticsLoading(false));
  }, []);

  const loadBackendData = useCallback(() => {
    setAnalyticsLoading(true);
    fetchBackendState();
  }, [fetchBackendState]);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((data) => {
        if (active) setBackendHealth(data);
      })
      .catch(() => {
        if (active) setBackendHealth({ status: 'offline' });
      });

    fetchAnalytics()
      .then((data) => {
        if (!active) return;
        setAnalytics(data);
        setAnalyticsError('');
      })
      .catch((err) => {
        if (!active) return;
        setAnalyticsError(
          err?.message || 'Unable to load dataset analytics from FastAPI backend.'
        );
      })
      .finally(() => {
        if (active) setAnalyticsLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  const handleAnalyzeRoute = useCallback((route) => {
    setPrefillRoute({ ...route, _ts: Date.now() });
    setActivePage('Delay Prediction');
    setSidebarOpen(false);
  }, []);

  const summary = analytics?.summary;
  const chartData = analytics?.monthly_data || [];
  const statusDist = analytics?.status_distribution || [];

  const filteredOperations = useMemo(() => {
    const ops = analytics?.recent_operations || [];
    const q = searchQuery.trim().toLowerCase();
    if (!q) return ops;
    return ops.filter(
      (op) =>
        op.id.toLowerCase().includes(q) ||
        op.airline.toLowerCase().includes(q) ||
        op.airline_code.toLowerCase().includes(q) ||
        op.route.toLowerCase().includes(q) ||
        op.origin.toLowerCase().includes(q) ||
        op.destination.toLowerCase().includes(q)
    );
  }, [analytics, searchQuery]);

  const onTimePct = summary?.on_time_pct ?? 0;
  const delayedPct = summary?.delayed_pct ?? 0;
  const circleGradient = summary
    ? `conic-gradient(#20b77c 0% ${onTimePct}%, #f3a43b ${onTimePct}% ${
        onTimePct + delayedPct
      }%, #e76565 ${onTimePct + delayedPct}% 100%)`
    : undefined;

  const statusDotClass =
    backendHealth?.status === 'ok'
      ? 'status-ok'
      : backendHealth?.status === 'degraded'
      ? 'status-degraded'
      : backendHealth?.status === 'offline'
      ? 'status-offline'
      : 'status-ok';

  // PAGE NAVIGATION
  const renderPage = () => {
    switch (activePage) {
      case 'Flight Data Input':
        return <FlightDataInput prefillRoute={prefillRoute} />;

      case 'Historical Analytics':
        return <HistoricalAnalytics onAnalyzeRoute={handleAnalyzeRoute} />;

      case 'Delay Prediction':
        return (
          <DelayPrediction
            key={prefillRoute?._ts || 'delay'}
            prefillRoute={prefillRoute}
          />
        );

      case 'Cancellation Prediction':
        return <CancellationPrediction prefillRoute={prefillRoute} />;

      case 'Route Analytics':
        return (
          <RouteAnalytics
            analytics={analytics}
            loading={analyticsLoading}
            error={analyticsError}
            onAnalyzeRoute={handleAnalyzeRoute}
          />
        );

      default:
        return null;
    }
  };

  return (
    <div className="app-container">
      {/* SIDEBAR */}
      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-icon">
            <Plane size={25} />
          </div>

          <div>
            <h2>
              Flight<span>IQ</span>
            </h2>
            <p>INTELLIGENCE SYSTEM</p>
          </div>

          <button
            className="close-sidebar"
            onClick={() => setSidebarOpen(false)}
          >
            <XCircle size={20} />
          </button>
        </div>

        <div className="menu-label">MAIN MENU</div>

        <nav className="navigation">
          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <button
                key={item.name}
                className={`nav-item ${
                  activePage === item.name ? 'active' : ''
                }`}
                onClick={() => {
                  setActivePage(item.name);
                  setSidebarOpen(false);
                }}
              >
                <Icon size={19} />
                <span>{item.name}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <button
            type="button"
            className="nav-item"
            onClick={() => setSettingsOpen(true)}
          >
            <Settings size={19} />
            <span>Settings</span>
          </button>

          <div className="system-status">
            <div className={`status-dot ${statusDotClass}`}></div>

            <div>
              <strong>
                {backendHealth?.status === 'ok'
                  ? 'ML API Online'
                  : backendHealth?.status === 'degraded'
                  ? 'ML API Degraded'
                  : backendHealth?.status === 'offline'
                  ? 'ML API Offline'
                  : 'Checking API...'}
              </strong>
              <p>
                {backendHealth?.total_routes_indexed
                  ? `${backendHealth.total_routes_indexed.toLocaleString()} routes • ${
                      Object.keys(backendHealth.models || {}).length
                    }/3 models`
                  : 'FastAPI XGBoost Backend'}
              </p>
            </div>
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">
        {/* TOPBAR */}
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu"
              onClick={() => setSidebarOpen(!sidebarOpen)}
            >
              <Menu size={22} />
            </button>

            <div>
              <p className="breadcrumb">Pages / {activePage}</p>
              <h2>{activePage}</h2>
            </div>
          </div>

          <div className="topbar-right">
            <div className="search-box">
              <Search size={18} />
              <input
                type="text"
                placeholder="Filter routes or airlines..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && activePage !== 'Dashboard') {
                    setActivePage('Dashboard');
                  }
                }}
              />
            </div>

            <div className="notification-wrapper">
              <button
                type="button"
                className="notification-button"
                aria-label="System notifications"
                onClick={() => setNotificationsOpen((prev) => !prev)}
              >
                <Bell size={20} />
                <span></span>
              </button>

              {notificationsOpen && (
                <div className="notif-popover">
                  <h4>System Status</h4>
                  <p>
                    API:{' '}
                    <strong>
                      {backendHealth?.status
                        ? backendHealth.status.toUpperCase()
                        : 'UNKNOWN'}
                    </strong>
                  </p>
                  <p>
                    Loaded Models:{' '}
                    <strong>
                      {Object.keys(backendHealth?.models || {}).length} / 3
                    </strong>
                  </p>
                  {backendHealth?.missing_models?.length > 0 && (
                    <p className="notif-warn">
                      Missing: {backendHealth.missing_models.join(', ')}
                    </p>
                  )}
                  <button
                    type="button"
                    className="notif-action"
                    onClick={() => {
                      setNotificationsOpen(false);
                      setSettingsOpen(true);
                    }}
                  >
                    Open Diagnostics
                  </button>
                </div>
              )}
            </div>

            <div className="profile">
              <div className="profile-avatar">FA</div>

              <div>
                <strong>Flight Admin</strong>
                <p>Administrator</p>
              </div>
            </div>
          </div>
        </header>

        {/* PAGE CONTENT */}
        {activePage === 'Dashboard' ? (
          <section className="dashboard-body">
            <div className="welcome-section">
              <div>
                <p className="eyebrow">FLIGHT ANALYTICS OVERVIEW</p>
                <h1>Welcome to FlightIQ</h1>
                <p className="welcome-text">
                  Monitor U.S. flight performance, analyze{' '}
                  {summary ? summary.total_flights.toLocaleString() : '5.3M+'}{' '}
                  historical records, and predict flight delays &amp; cancellations.
                </p>
              </div>

              <button
                type="button"
                className="date-button"
                onClick={() => setActivePage('Delay Prediction')}
              >
                <CalendarDays size={17} />
                Run Live Prediction
              </button>
            </div>

            {analyticsError && !analytics && (
              <div
                className="pred-error-box"
                role="alert"
                style={{
                  marginBottom: 20,
                  justifyContent: 'space-between',
                  alignItems: 'center',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <AlertTriangle size={17} />
                  <span>{analyticsError}</span>
                </div>
                <button
                  type="button"
                  className="table-analyze-btn"
                  onClick={loadBackendData}
                >
                  Retry
                </button>
              </div>
            )}

            {/* STATISTICS */}
            <div className="stats-grid">
              <div className="stat-card">
                <div className="stat-top">
                  <div className="stat-icon blue">
                    <Plane size={21} />
                  </div>
                  <span className="trend positive">
                    {summary ? `${summary.total_routes.toLocaleString()} routes` : 'U.S. DOT'}
                  </span>
                </div>
                <p>Total Flights</p>
                <h2>{summary ? summary.total_flights.toLocaleString() : '—'}</h2>
                <small>
                  {summary
                    ? `${summary.total_airlines} airlines • ${summary.total_origins} origins`
                    : 'Historical flights indexed'}
                </small>
              </div>

              <div className="stat-card">
                <div className="stat-top">
                  <div className="stat-icon orange">
                    <Clock size={21} />
                  </div>
                  <span className="trend negative">
                    {summary ? `${summary.delayed_pct}%` : '—'}
                  </span>
                </div>
                <p>Delayed Flights</p>
                <h2>{summary ? summary.delayed_flights.toLocaleString() : '—'}</h2>
                <small>
                  {summary
                    ? `Avg ${summary.avg_delayed_minutes} mins when delayed`
                    : 'Arrival delay ≥ 15 mins'}
                </small>
              </div>

              <div className="stat-card">
                <div className="stat-top">
                  <div className="stat-icon red">
                    <XCircle size={21} />
                  </div>
                  <span className="trend negative">
                    {summary ? `${summary.cancelled_pct}%` : '—'}
                  </span>
                </div>
                <p>Cancelled Flights</p>
                <h2>{summary ? summary.cancelled_flights.toLocaleString() : '—'}</h2>
                <small>Historical cancellations in dataset</small>
              </div>

              <div className="stat-card">
                <div className="stat-top">
                  <div className="stat-icon green">
                    <CircleCheck size={21} />
                  </div>
                  <span className="trend positive">
                    {summary ? `${summary.avg_delay_minutes}m avg` : '—'}
                  </span>
                </div>
                <p>On-Time Performance</p>
                <h2>{summary ? `${summary.on_time_pct}%` : '—'}</h2>
                <small>
                  {summary
                    ? `${summary.on_time_flights.toLocaleString()} on-time departures`
                    : 'Overall on-time share'}
                </small>
              </div>
            </div>

            {/* CHARTS */}
            <div className="content-grid">
              <div className="panel chart-panel">
                <div className="panel-header">
                  <div>
                    <h3>Historical Delay Analysis</h3>
                    <p>Monthly average arrival delay trend across U.S. flights</p>
                  </div>

                  <button
                    type="button"
                    className="period-button"
                    onClick={() => setActivePage('Historical Analytics')}
                  >
                    Full Report
                  </button>
                </div>

                <div className="chart-legend">
                  <span className="legend-dot"></span>
                  Average Delay (Minutes)
                </div>

                <div className="chart-container">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={chartData}>
                      <defs>
                        <linearGradient
                          id="delayGradient"
                          x1="0"
                          y1="0"
                          x2="0"
                          y2="1"
                        >
                          <stop
                            offset="0%"
                            stopColor="#2878f0"
                            stopOpacity={0.25}
                          />
                          <stop
                            offset="100%"
                            stopColor="#2878f0"
                            stopOpacity={0.01}
                          />
                        </linearGradient>
                      </defs>

                      <CartesianGrid
                        strokeDasharray="4 4"
                        vertical={false}
                        stroke="#e9edf4"
                      />

                      <XAxis
                        dataKey="month"
                        axisLine={false}
                        tickLine={false}
                        tick={{ fill: '#8792a5', fontSize: 12 }}
                      />

                      <YAxis
                        axisLine={false}
                        tickLine={false}
                        tick={{ fill: '#8792a5', fontSize: 12 }}
                      />

                      <Tooltip
                        formatter={(value) => [`${value} mins`, 'Avg Delay']}
                      />

                      <Area
                        type="monotone"
                        dataKey="delay"
                        stroke="#2878f0"
                        strokeWidth={3}
                        fill="url(#delayGradient)"
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* PERFORMANCE */}
              <div className="panel performance-panel">
                <div className="panel-header">
                  <div>
                    <h3>Flight Performance</h3>
                    <p>Overall flight status distribution</p>
                  </div>

                  <Activity size={20} className="panel-icon" />
                </div>

                <div
                  className="performance-circle"
                  style={circleGradient ? { background: circleGradient } : undefined}
                >
                  <div className="circle-inner">
                    <h2>{summary ? `${onTimePct}%` : '—'}</h2>
                    <p>On Time</p>
                  </div>
                </div>

                <div className="performance-list">
                  {statusDist.map((item) => {
                    const dotClass =
                      item.name === 'On Time'
                        ? 'green-dot'
                        : item.name === 'Delayed'
                        ? 'orange-dot'
                        : 'red-dot';
                    return (
                      <div key={item.name}>
                        <span className="performance-label">
                          <i className={`dot ${dotClass}`}></i>
                          {item.name}
                        </span>
                        <strong>{item.value}%</strong>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* TOP CARRIER OPERATIONS */}
            <div className="panel flights-panel">
              <div className="panel-header">
                <div>
                  <h3>Top Carrier Routes Overview</h3>
                  <p>
                    Busiest U.S. carrier-route corridors from historical records
                    (click Analyze to run live inference)
                  </p>
                </div>

                <button
                  type="button"
                  className="view-all-button"
                  onClick={() => setActivePage('Route Analytics')}
                >
                  View All <ArrowUpRight size={15} />
                </button>
              </div>

              <div className="table-wrapper">
                <table>
                  <thead>
                    <tr>
                      <th>CORRIDOR ID</th>
                      <th>AIRLINE</th>
                      <th>ROUTE</th>
                      <th>PEAK DEP</th>
                      <th>FLIGHTS</th>
                      <th>STATUS</th>
                      <th>ACTION</th>
                    </tr>
                  </thead>

                  <tbody>
                    {filteredOperations.length === 0 ? (
                      <tr>
                        <td colSpan={7} style={{ textAlign: 'center', padding: 24 }}>
                          {analyticsLoading
                            ? 'Loading carrier routes...'
                            : `No routes match "${searchQuery}".`}
                        </td>
                      </tr>
                    ) : (
                      filteredOperations.slice(0, 6).map((flight) => (
                        <tr key={flight.id}>
                          <td className="flight-id">{flight.id}</td>
                          <td>{flight.airline}</td>
                          <td>{flight.route}</td>
                          <td>{flight.time}</td>
                          <td>{flight.flights.toLocaleString()}</td>
                          <td>
                            <span
                              className={`status-badge ${flight.status
                                .toLowerCase()
                                .replace(/\s+/g, '-')}`}
                            >
                              {flight.status} ({flight.delay_rate_pct}%)
                            </span>
                          </td>
                          <td>
                            <button
                              type="button"
                              className="table-analyze-btn"
                              onClick={() =>
                                handleAnalyzeRoute({
                                  origin: flight.origin,
                                  destination: flight.destination,
                                  airline: flight.airline_code,
                                })
                              }
                            >
                              Analyze
                            </button>
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            {/* INFORMATION BANNER */}
            <div className="info-banner">
              <div className="info-icon">
                <CloudSun size={23} />
              </div>

              <div>
                <h3>XGBoost ML Integration Active</h3>

                <p>
                  Delay Probability, Delay Duration Regression, Cancellation Risk,
                  and Dataset Analytics are connected to the FastAPI XGBoost
                  inference engine (
                  {backendHealth?.total_routes_indexed
                    ? `${backendHealth.total_routes_indexed.toLocaleString()} U.S. routes indexed`
                    : '15 pre-flight features'}
                  ).
                </p>
              </div>

              <AlertTriangle size={20} className="info-alert" />
            </div>

            <footer className="footer">
              <p>
                © 2026 FlightIQ — Flight Delay &amp; Cancellation Prediction System
              </p>

              <span>Powered by Machine Learning</span>
            </footer>
          </section>
        ) : (
          renderPage()
        )}
      </main>

      {/* SETTINGS / DIAGNOSTICS MODAL */}
      {settingsOpen && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="System & Model Diagnostics"
          onClick={() => setSettingsOpen(false)}
        >
          <div className="settings-modal" onClick={(e) => e.stopPropagation()}>
            <div className="settings-modal-header">
              <div>
                <h3>System &amp; Model Diagnostics</h3>
                <p>FastAPI + XGBoost backend connectivity and model inventory</p>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setSettingsOpen(false)}
              >
                <XCircle size={20} />
              </button>
            </div>

            <div className="settings-summary-row">
              <div>
                <span>API Base URL</span>
                <strong>{API_BASE_URL}</strong>
              </div>
              <div>
                <span>Backend Status</span>
                <strong
                  className={
                    backendHealth?.status === 'ok' ? 'text-ok' : 'text-danger'
                  }
                >
                  {(backendHealth?.status || 'unknown').toUpperCase()}
                </strong>
              </div>
              <div>
                <span>Delay Threshold</span>
                <strong>
                  {backendHealth?.delay_threshold != null
                    ? `${(backendHealth.delay_threshold * 100).toFixed(1)}%`
                    : '24.0%'}
                </strong>
              </div>
              <div>
                <span>Cancel Alert Threshold</span>
                <strong>
                  {backendHealth?.cancel_threshold != null
                    ? `${(backendHealth.cancel_threshold * 100).toFixed(1)}%`
                    : '84.1%'}
                </strong>
              </div>
            </div>

            <div className="settings-models-list">
              <h4>Loaded XGBoost Models</h4>
              {Object.entries(backendHealth?.models || {}).length === 0 ? (
                <p className="settings-empty">
                  No models reported. Ensure the FastAPI server is running on{' '}
                  {API_BASE_URL}.
                </p>
              ) : (
                Object.entries(backendHealth.models).map(([key, info]) => (
                  <div key={key} className="settings-model-item">
                    <div>
                      <strong>{key}</strong>
                      <span>
                        {info.filename} • {info.type}
                      </span>
                    </div>
                    <span className="settings-feature-pill">
                      {info.n_features} features
                    </span>
                  </div>
                ))
              )}
            </div>

            <div className="settings-modal-footer">
              <button
                type="button"
                className="settings-refresh-btn"
                onClick={loadBackendData}
              >
                <RefreshCw size={15} />
                Refresh Status
              </button>
              <button
                type="button"
                className="settings-close-btn"
                onClick={() => setSettingsOpen(false)}
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
