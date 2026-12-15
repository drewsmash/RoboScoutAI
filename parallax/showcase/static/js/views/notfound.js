import { h } from '../ui.js';

export async function render({ missing } = {}) {
  return {
    title: 'Page not found',
    node: h('div.wrap.page-pad.notfound',
      h('h1.page-title', 'Nothing here'),
      h('p.lede', missing
        ? 'We have not published this event, team or match. It may not have been processed yet, or the link has a typo.'
        : 'There is no page at this address.'),
      h('p', h('a.btn', { href: '/events' }, 'See published events'), ' ', h('a.btn.btn-quiet', { href: '/' }, 'Go to the home page'))),
  };
}
