/**
 * Which tiers' providers answered a request. A tier counts the moment its
 * provider's 2xx status arrives, so a reply refused after that (by the
 * provider's own code, a time limit while the body is still coming, or the
 * gateway's checks) still counts: its quota was spent. The report is keyed
 * by the call's abort signal, which every provider call already carries to
 * the network.
 */
const listeners = new WeakMap<AbortSignal, () => void>();

/** Calls `listener` when a provider answers a call made with `signal`. */
export function onProviderAnswer(signal: AbortSignal, listener: () => void): void {
  listeners.set(signal, listener);
}

/** Reports that the provider called with `signal` answered with a 2xx. */
export function providerAnswered(signal: AbortSignal | undefined): void {
  if (signal) listeners.get(signal)?.();
}
