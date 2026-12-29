// @ts-check
import { defineConfig } from 'astro/config';

import sitemap from '@astrojs/sitemap';

// https://astro.build/config
export default defineConfig({
  site: 'https://nanophotonicslab.com',

  redirects: {
    '/research/': '/lab/',
    '/publications/': '/about/',
    '/team/': '/about/',
  },

  integrations: [
    sitemap({
      filter: (page) => !/^\/lab\/(workbench|molecular-eels|ribbons-pwf)(?:\/|$)/.test(new URL(page).pathname),
    }),
  ],
});
