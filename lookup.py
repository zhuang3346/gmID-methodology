"""Four-dimensional gm/ID interpolation on validated device data (SI units)."""

from itertools import product
import json
from pathlib import Path

import numpy as np


class LookupDomainError(ValueError):
    """Bias cannot be evaluated from the measured grid."""


class DeviceLUT:
    def __init__(self, path):
        path = Path(path)
        self.metadata = json.loads(path.with_suffix('.json').read_text())
        self.coordinates = tuple(self.metadata['coordinates'])
        with np.load(str(path), allow_pickle=False) as data:
            self.axes = tuple(data[name].copy() for name in self.coordinates)
            self.valid = data['valid'].copy()
            self.fields = {name: data[name].copy() for name in self.metadata['fields']}

    def _neighbors(self, axis, value):
        if not np.isfinite(value):
            raise LookupDomainError('Coordinate must be finite')
        index = int(np.searchsorted(axis, value))
        atol = max(np.finfo(float).eps * max(abs(value), np.max(abs(axis))) * 16, 1e-25)
        for adjacent in (index, index-1):
            if 0 <= adjacent < len(axis) and abs(axis[adjacent]-value) <= atol:
                return [(adjacent, 1.)]
        if not 0 < index < len(axis):
            raise LookupDomainError('Coordinate {} outside [{}, {}]'.format(value, axis[0], axis[-1]))
        fraction = (value-axis[index-1])/(axis[index]-axis[index-1])
        return [(index-1, 1-fraction), (index, fraction)]

    def _at_point(self, field, point):
        if field == 'saturation_proxy':
            return int(self._at_point('vdsat_margin_calc', point) > 0)
        values = self.fields[field]
        choices = [self._neighbors(axis, value) for axis, value in zip(self.axes, point)]
        terms = []
        for corner in product(*choices):
            key, weights = zip(*corner)
            value = values[key]
            if not self.valid[key] or not np.isfinite(value):
                raise LookupDomainError('Interpolation cell contains an invalid point for '+field)
            terms.append((value, float(np.prod(weights))))
        if field == 'region':
            # A categorical OP code is returned from the closest measured corner.
            return int(max(terms, key=lambda term: term[1])[0])
        return sum(value*weight for value, weight in terms)

    def _bias(self, bias, keys):
        if set(bias) != set(keys):
            raise TypeError('Expected coordinate arguments {}'.format(', '.join(keys)))
        return np.broadcast_arrays(*(np.asarray(bias[key], dtype=float) for key in keys))

    def lookup(self, parameter, **bias):
        arrays = self._bias(bias, self.coordinates)
        result = np.empty(arrays[0].shape, dtype=int if parameter == 'region' else float)
        for index in np.ndindex(result.shape):
            result[index] = self._at_point(parameter, tuple(x[index] for x in arrays))
        return result.item() if result.ndim == 0 else result

    def lookup_by_gmid(self, parameter, gm_id, branch=None, saturation=False, **bias):
        """Interpolate each adjacent gate interval and explicitly handle multiple roots."""
        keys = (self.coordinates[0],) + self.coordinates[2:]
        arrays = self._bias(dict(bias, gm_id=gm_id), keys+('gm_id',))
        if branch not in (None, 'lowest_gate', 'highest_gate'):
            raise ValueError('branch must be lowest_gate or highest_gate')
        result = np.empty(arrays[0].shape)
        gates = self.axes[1]
        for index in np.ndindex(result.shape):
            length, drain, body, target = (x[index] for x in arrays)
            if not np.isfinite(target) or target <= 0:
                raise ValueError('gm_id must be finite and positive')
            curve = np.full(len(gates), np.nan)
            for i, gate in enumerate(gates):
                try:
                    curve[i] = self._at_point('gm_id', (length, gate, drain, body))
                except LookupDomainError:
                    continue
            exact = np.isclose(curve, target, atol=1e-10, rtol=1e-10)
            if np.any(exact[:-1] & exact[1:]):
                raise LookupDomainError('gm/ID equals the target across a flat gate interval')
            roots = gates[exact].tolist()
            for j in range(len(gates)-1):
                a, b = curve[j], curve[j+1]
                if exact[j] or exact[j+1] or not (np.isfinite(a) and np.isfinite(b)):
                    continue
                if min(a,b) < target < max(a,b):
                    roots.append(gates[j]+(target-a)/(b-a)*(gates[j+1]-gates[j]))
            if saturation:
                roots = [gate for gate in roots if self._at_point(
                    'vdsat_margin_calc', (length, gate, drain, body)) > 0]
            if not roots:
                raise LookupDomainError('No gm/ID root in the requested operating domain')
            if len(roots) > 1 and branch is None:
                raise LookupDomainError('Multiple gm/ID roots: {}'.format(sorted(roots)))
            gate = max(roots) if branch == 'highest_gate' else min(roots)
            if parameter == self.coordinates[1]:
                result[index] = gate
            else:
                result[index] = self._at_point(parameter, (length, gate, drain, body))
        return result.item() if result.ndim == 0 else result

    def size_for_gm(self, gm, gm_id, **bias):
        gm, target = np.broadcast_arrays(np.asarray(gm, dtype=float), np.asarray(gm_id, dtype=float))
        if np.any(~np.isfinite(gm)) or np.any(gm <= 0):
            raise ValueError('target gm must be positive and finite')
        density = self.lookup_by_gmid('current_density', target, **bias)
        if np.any(np.asarray(density) <= 0):
            raise LookupDomainError('A positive current density is required for sizing')
        current = gm/target
        return current, current/density
