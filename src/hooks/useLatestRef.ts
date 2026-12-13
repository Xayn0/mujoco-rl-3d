import { useLayoutEffect, useRef, type RefObject } from 'react';

/**
 * Ref that always holds the latest committed `value`, for imperative code (render loops, DOM event
 * handlers) that must read current props without being torn down and re-created on every change.
 */
export function useLatestRef<T>(value: T): RefObject<T> {
  const ref = useRef(value);
  useLayoutEffect(() => {
    ref.current = value;
  });
  return ref;
}
