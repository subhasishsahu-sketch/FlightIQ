import { useMemo, useState } from 'react';
import {
  Map,
  Plane,
  Clock,
  TrendingUp,
  MapPin,
  ArrowRight,
  Activity,
  Search,
  Loader2,
  AlertTriangle,
} from 'lucide-react';

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';

import './RouteAnalytics.css';

function RouteAnalytics({ analytics = null, loading = false, error = '', onAnalyzeRoute }) {
  const [viewMode, setViewMode] = useState('volume'); // 'volume' | 'delayed'
  const [routeQuery, setRouteQuery] = useState('');

  const summary = analytics?.routes_summary;
  const topVolumeRoutes = analytics?.top_routes || [];
  const topDelayedRoutes = analytics?.top_delayed_routes || [];

  const activeList = viewMode === 'delayed' ? topDelayedRoutes : topVolumeRoutes;

  const filteredRoutes = useMemo(() => {
    const q = routeQuery.trim().toUpperCase();
    if (!q) return activeList;
    return activeList.filter(
      (r) =>
        r.origin.includes(q) ||
        r.destination.includes(q) ||
        r.code.toUpperCase().includes(q) ||
        r.route_key.includes(q)
    );
  }, [activeList, routeQuery]);

  const chartData = useMemo(
    () =>
      filteredRoutes.slice(0, 8).map((r) => ({
        route: r.code,
        delay: r.avg_delay,
      })),
    [filteredRoutes]
  );

  if (loading && !analytics) {
    return (
      <div className="route-analytics-page">
        <div className="route-chart-panel" style={{ textAlign: 'center', padding: '50px 24px' }}>
          <Loader2 size={32} className="spin" style={{ color: '#2878f0', marginBottom: 12 }} />
          <h3>Loading U.S. Route Intelligence...</h3>
          <p style={{ color: '#8792a5', fontSize: 13, marginTop: 6 }}>
            Fetching route performance metrics from FastAPI backend.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="route-analytics-page">
      {/* PAGE HEADER */}
      <div className="route-page-header">
        <div>
          <p className="route-eyebrow">FLIGHT ROUTE INTELLIGENCE</p>
          <h1>Route Analytics</h1>
          <p>
            Analyze U.S. route performance, flight frequency, and average delays
            across {summary ? summary.total_routes.toLocaleString() : '4,662'} indexed routes.
          </p>
        </div>

        <div className="route-controls-group">
          <button
            type="button"
            className={`route-filter-button ${viewMode === 'volume' ? 'active' : ''}`}
            onClick={() => setViewMode('volume')}
          >
            <Activity size={16} />
            Top Volume
          </button>
          <button
            type="button"
            className={`route-filter-button ${viewMode === 'delayed' ? 'active' : ''}`}
            onClick={() => setViewMode('delayed')}
          >
            <Clock size={16} />
            Highest Delay
          </button>
        </div>
      </div>

      {error && !analytics && (
        <div className="pred-error-box" role="alert" style={{ marginBottom: 20 }}>
          <AlertTriangle size={17} />
          <span>{error}</span>
        </div>
      )}

      {/* STATISTICS */}
      <div className="route-stats-grid">
        <div className="route-stat-card">
          <div className="route-stat-icon blue">
            <Map size={21} />
          </div>
          <p>Total Routes</p>
          <h2>{summary ? summary.total_routes.toLocaleString() : '—'}</h2>
          <small>Indexed U.S. routes</small>
        </div>

        <div className="route-stat-card">
          <div className="route-stat-icon green">
            <Plane size={21} />
          </div>
          <p>Most Active Route</p>
          <h2>{summary ? summary.most_active_route : '—'}</h2>
          <small>
            {summary
              ? `${summary.most_active_flights.toLocaleString()} flights recorded`
              : 'Busiest corridor'}
          </small>
        </div>

        <div className="route-stat-card">
          <div className="route-stat-icon orange">
            <Clock size={21} />
          </div>
          <p>Average Route Delay</p>
          <h2>{summary ? `${summary.avg_route_delay} min` : '—'}</h2>
          <small>Mean arrival delay across routes</small>
        </div>

        <div className="route-stat-card">
          <div className="route-stat-icon purple">
            <TrendingUp size={21} />
          </div>
          <p>Best Route Performance</p>
          <h2>{summary ? `${summary.best_route_performance}%` : '—'}</h2>
          <small>
            {summary
              ? `${summary.best_route_code} (≥500 flights)`
              : 'On-time performance'}
          </small>
        </div>
      </div>

      {/* CHART */}
      <div className="route-chart-panel">
        <div className="route-panel-header">
          <div>
            <h3>
              Average Delay by Route ({viewMode === 'delayed' ? 'Highest Delay' : 'Top Volume'})
            </h3>
            <p>Comparison of average arrival delays (minutes) across top displayed routes</p>
          </div>

          <span className="route-chart-label">Minutes</span>
        </div>

        <div className="route-chart-container">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              margin={{ top: 15, right: 20, left: 0, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="4 4" vertical={false} stroke="#e9edf4" />
              <XAxis
                dataKey="route"
                axisLine={false}
                tickLine={false}
                tick={{ fill: '#8792a5', fontSize: 12 }}
              />
              <YAxis
                axisLine={false}
                tickLine={false}
                tick={{ fill: '#8792a5', fontSize: 12 }}
              />
              <Tooltip formatter={(value) => [`${value} mins`, 'Avg Delay']} />
              <Bar
                dataKey="delay"
                fill={viewMode === 'delayed' ? '#f09a38' : '#2878f0'}
                radius={[6, 6, 0, 0]}
                barSize={38}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ROUTE TABLE */}
      <div className="route-table-panel">
        <div className="route-panel-header">
          <div>
            <h3>
              {viewMode === 'delayed' ? 'Most Delayed Flight Routes' : 'Popular Flight Routes'}
            </h3>
            <p>Click &ldquo;Analyze&rdquo; on any route to run live XGBoost delay &amp; cancellation inference</p>
          </div>

          <div className="route-table-tools">
            <div className="route-search-box">
              <Search size={15} />
              <input
                type="text"
                placeholder="Filter airport (e.g. LAX, ORD)..."
                value={routeQuery}
                onChange={(e) => setRouteQuery(e.target.value)}
              />
            </div>
            <span className="route-table-count">{filteredRoutes.length} Routes</span>
          </div>
        </div>

        <div className="route-table-wrapper">
          <table>
            <thead>
              <tr>
                <th>ROUTE</th>
                <th>DISTANCE</th>
                <th>FLIGHT COUNT</th>
                <th>AVG. DELAY</th>
                <th>ON-TIME PERFORMANCE</th>
                <th>ACTION</th>
              </tr>
            </thead>

            <tbody>
              {filteredRoutes.length === 0 ? (
                <tr>
                  <td colSpan={6} style={{ textAlign: 'center', padding: '24px' }}>
                    No routes matched &ldquo;{routeQuery}&rdquo;.
                  </td>
                </tr>
              ) : (
                filteredRoutes.slice(0, 25).map((route) => (
                  <tr key={route.route_key}>
                    <td>
                      <div className="route-name-cell">
                        <div className="route-map-icon">
                          <MapPin size={17} />
                        </div>
                        <div>
                          <strong>{route.code}</strong>
                          <p>
                            {route.origin}
                            <ArrowRight size={12} />
                            {route.destination}
                          </p>
                        </div>
                      </div>
                    </td>

                    <td>{route.distance.toLocaleString()} mi</td>

                    <td className="route-flight-count">
                      {route.flights.toLocaleString()}
                    </td>

                    <td>
                      <span className="route-delay-badge">{route.avg_delay} min</span>
                    </td>

                    <td>
                      <div className="route-performance">
                        <strong>{route.on_time_pct}%</strong>
                        <div className="route-progress">
                          <div style={{ width: `${Math.min(100, route.on_time_pct)}%` }} />
                        </div>
                      </div>
                    </td>

                    <td>
                      {onAnalyzeRoute && (
                        <button
                          type="button"
                          className="route-analyze-btn"
                          onClick={() =>
                            onAnalyzeRoute({
                              origin: route.origin,
                              destination: route.destination,
                            })
                          }
                        >
                          Analyze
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

      {/* INSIGHT */}
      <div className="route-insight">
        <div className="route-insight-icon">
          <Activity size={23} />
        </div>

        <div>
          <h3>Route Performance Insight</h3>
          <p>
            Historical metrics cover {summary ? summary.total_routes.toLocaleString() : '4,662'}{' '}
            U.S. airport pairs. Selecting any route opens the XGBoost prediction engine with
            its indexed distance, scheduled flight time, and hub congestion patterns.
          </p>
        </div>
      </div>

      <footer className="route-footer">
        © 2026 FlightIQ — Route Analytics
        <span>Connected to FastAPI dataset aggregations</span>
      </footer>
    </div>
  );
}

export default RouteAnalytics;
