export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

async function handleJsonResponse(response) {
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const rawDetail = data?.detail;
    const message =
      (typeof rawDetail === 'object' && rawDetail?.message) ||
      rawDetail ||
      data?.message ||
      `Request failed with status ${response.status}`;
    throw new Error(typeof message === 'string' ? message : JSON.stringify(message));
  }
  return data;
}

export async function fetchHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  return handleJsonResponse(response);
}

export async function fetchOptions() {
  const response = await fetch(`${API_BASE_URL}/options`);
  return handleJsonResponse(response);
}

export async function fetchAnalytics() {
  const response = await fetch(`${API_BASE_URL}/analytics`);
  return handleJsonResponse(response);
}

export async function fetchAirlineAnalytics(query = 'ALL') {
  const response = await fetch(
    `${API_BASE_URL}/analytics/airline?q=${encodeURIComponent(query)}`
  );
  return handleJsonResponse(response);
}

export async function predictFlight(payload) {
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleJsonResponse(response);
}

export function parseDepHour(departureTime) {
  if (!departureTime || typeof departureTime !== 'string') return null;
  const [hourStr] = departureTime.split(':');
  const hour = Number.parseInt(hourStr, 10);
  if (Number.isNaN(hour) || hour < 0 || hour > 23) return null;
  return hour;
}

export function getDayOfWeekLabel(flightDate) {
  if (!flightDate) return '';
  const [y, m, d] = flightDate.split('-').map(Number);
  if (!y || !m || !d) return '';
  const dt = new Date(Date.UTC(y, m - 1, d));
  if (Number.isNaN(dt.getTime())) return '';
  return dt.toLocaleDateString('en-US', { weekday: 'long', timeZone: 'UTC' });
}
