import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  fetchOptions,
  getDayOfWeekLabel,
  parseDepHour,
  predictFlight,
} from '../api/flightApi';
import fallbackOptions from '../data/flightOptionsFallback.json';

const INITIAL_FORM = {
  airline: '',
  flightNumber: '',
  origin: '',
  destination: '',
  flightDate: '',
  departureTime: '',
  distance: '',
  dayOfWeek: '',
};

function buildInitialForm(prefillRoute, distancesMap) {
  if (!prefillRoute?.origin) return INITIAL_FORM;
  const orig = String(prefillRoute.origin).trim().toUpperCase();
  const dest = prefillRoute.destination
    ? String(prefillRoute.destination).trim().toUpperCase()
    : '';
  const airl = prefillRoute.airline
    ? String(prefillRoute.airline).trim().toUpperCase()
    : '';
  const routeDist =
    orig && dest ? distancesMap?.[`${orig}_${dest}`] ?? '' : '';
  return {
    ...INITIAL_FORM,
    origin: orig,
    destination: dest,
    airline: airl,
    distance: routeDist !== '' ? String(routeDist) : '',
  };
}

export function useFlightPredictionForm(prefillRoute = null) {
  const [formData, setFormData] = useState(() =>
    buildInitialForm(prefillRoute, fallbackOptions.route_distances)
  );
  const [airlines, setAirlines] = useState(fallbackOptions.airlines || []);
  const [validRoutes, setValidRoutes] = useState(
    fallbackOptions.valid_routes || {}
  );
  const [routeDistances, setRouteDistances] = useState(
    fallbackOptions.route_distances || {}
  );
  const [optionsLoading, setOptionsLoading] = useState(false);
  const [optionsError, setOptionsError] = useState('');

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);

  useEffect(() => {
    let active = true;
    fetchOptions()
      .then((data) => {
        if (!active) return;
        if (data?.airlines?.length) setAirlines(data.airlines);
        if (data?.valid_routes) setValidRoutes(data.valid_routes);
        if (data?.route_distances) setRouteDistances(data.route_distances);
        setOptionsError('');
      })
      .catch(() => {
        if (!active) return;
        setOptionsError('');
      })
      .finally(() => {
        if (active) setOptionsLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  const originOptions = useMemo(
    () => Object.keys(validRoutes).sort(),
    [validRoutes]
  );

  const destinationOptions = useMemo(() => {
    if (!formData.origin || !validRoutes[formData.origin]) return [];
    return validRoutes[formData.origin];
  }, [validRoutes, formData.origin]);

  const handleFieldChange = useCallback((e) => {
    const { name, value } = e.target;
    setFormData((prev) => {
      const next = { ...prev, [name]: value };
      if (name === 'flightDate') {
        next.dayOfWeek = getDayOfWeekLabel(value);
      }
      return next;
    });
    setError('');
    setResult(null);
  }, []);

  const handleOriginChange = useCallback(
    (originCode) => {
      setFormData((prev) => {
        const nextDests = validRoutes[originCode] || [];
        const keepDest = nextDests.includes(prev.destination)
          ? prev.destination
          : '';
        const routeDist =
          originCode && keepDest
            ? routeDistances[`${originCode}_${keepDest}`] ?? ''
            : '';
        return {
          ...prev,
          origin: originCode,
          destination: keepDest,
          distance: routeDist !== '' ? String(routeDist) : '',
        };
      });
      setError('');
      setResult(null);
    },
    [validRoutes, routeDistances]
  );

  const handleDestinationChange = useCallback(
    (destCode) => {
      setFormData((prev) => {
        const routeDist =
          prev.origin && destCode
            ? routeDistances[`${prev.origin}_${destCode}`] ?? ''
            : '';
        return {
          ...prev,
          destination: destCode,
          distance: routeDist !== '' ? String(routeDist) : prev.distance,
        };
      });
      setError('');
      setResult(null);
    },
    [routeDistances]
  );

  const handleSubmit = useCallback(
    async (e) => {
      e.preventDefault();
      setError('');

      const origin = formData.origin.trim().toUpperCase();
      const destination = formData.destination.trim().toUpperCase();
      const airline = formData.airline.trim().toUpperCase();
      const depHour = parseDepHour(formData.departureTime);

      if (!airline) {
        setError('Please select an airline.');
        return;
      }
      if (!origin || !validRoutes[origin]) {
        setError('Please select a valid U.S. origin airport IATA code.');
        return;
      }
      if (!destination || !(validRoutes[origin] || []).includes(destination)) {
        setError(`Please select a valid destination airport from ${origin}.`);
        return;
      }
      if (!formData.flightDate) {
        setError('Please select a flight date.');
        return;
      }
      if (depHour === null) {
        setError('Please enter a valid scheduled departure time.');
        return;
      }

      setLoading(true);
      try {
        const data = await predictFlight({
          origin,
          destination,
          airline,
          flight_date: formData.flightDate,
          dep_hour: depHour,
        });
        setResult(data);
      } catch (err) {
        setResult(null);
        setError(err?.message || 'Prediction request failed.');
      } finally {
        setLoading(false);
      }
    },
    [formData, validRoutes]
  );

  const handleReset = useCallback(() => {
    setFormData(INITIAL_FORM);
    setError('');
    setResult(null);
  }, []);

  return {
    formData,
    airlines,
    originOptions,
    destinationOptions,
    optionsLoading,
    optionsError,
    loading,
    error,
    result,
    handleFieldChange,
    handleOriginChange,
    handleDestinationChange,
    handleSubmit,
    handleReset,
  };
}
