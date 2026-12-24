// Every state remains usable without the motion library or when motion is reduced.
let active = false;
const gsap = window.gsap;
const contexts = new Map();
gsap?.matchMedia().add('(prefers-reduced-motion: no-preference)', () => {
  active = true;
  return () => {
    active = false;
    for (const animation of contexts.values()) animation.progress(1);
    contexts.clear();
  };
});

export function reveal(scope, targets, chart = false) {
  if (!active || !targets.length) return;
  contexts.get(scope)?.kill();
  const timeline = gsap.timeline({
    defaults: { ease: 'power3.out', clearProps: 'transform,opacity' },
    onComplete: () => contexts.delete(scope),
  });
  contexts.set(scope, timeline);
  if (chart) {
    timeline.fromTo(targets, { scaleX: 0.05 }, { scaleX: 1, duration: 0.38, stagger: 0.021 });
  } else {
    timeline.fromTo(targets, { opacity: 0.45, y: 4 }, { opacity: 1, y: 0, duration: 0.23, stagger: 0.025 });
  }
}
