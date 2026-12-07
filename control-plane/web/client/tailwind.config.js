/** One hue's shade scale, mapped onto a status token: tints for 50–200, the ink from 300 up. */
function statusHue(name, token) {
  const tint = (a) => `hsl(var(--${token}) / ${a})`;
  const ink = `hsl(var(--${token}) / <alpha-value>)`;
  return {
    [name]: {
      50: tint(0.06), 100: tint(0.1), 200: tint(0.2),
      300: ink, 400: ink, 500: ink, 600: ink, 700: ink, 800: ink, 900: ink, 950: ink,
    },
  };
}

/** @type {import('tailwindcss').Config} */
export default {
  darkMode: ["class"],
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        /** Geist and Geist Mono, the WorkAF faces (src/index.css). */
        sans: ['var(--font-sans)'],
        mono: ['var(--font-mono)'],
      },
      fontSize: {
        /** Older names kept so every view lands on a WorkAF role: nano is the 11px graph badge; micro and micro-plus
         *  are meta (12/16); ui is body (13.5/20). New code uses meta and body. */
        nano: ['0.6875rem', { lineHeight: '0.875rem' }],
        micro: ['0.75rem', { lineHeight: '1rem' }],
        'micro-plus': ['0.75rem', { lineHeight: '1rem' }],
        ui: ['0.84375rem', { lineHeight: '1.25rem' }],
        /** WorkAF type roles: 13.5/20 body and rows, 12/16 meta, 15/20 sheet heading, 22/28 page title, 28/32 figure. */
        body: ['0.84375rem', { lineHeight: '1.25rem' }],
        meta: ['0.75rem', { lineHeight: '1rem' }],
        heading: ['0.9375rem', { lineHeight: '1.25rem', fontWeight: '600' }],
        title: ['1.375rem', { lineHeight: '1.75rem', letterSpacing: '-0.01em', fontWeight: '600' }],
        figure: ['1.75rem', { lineHeight: '2rem', letterSpacing: '-0.01em', fontWeight: '600' }],
      },
      boxShadow: {
        xs: 'var(--shadow-xs)',
        float: 'var(--elev-2)',
      },
      maxHeight: {
        command: 'var(--command-list-max-height)',
      },
      spacing: {
        /** 60px — tree / combobox row indent (was pl-[3.75rem]) */
        15: '3.75rem',
        /** Row heights: a dense log row and the 40px hit area for interactive rows. */
        row: 'var(--row-h)',
        hit: '2.5rem',
        'row-dense': 'var(--row-dense-h)',
      },
      borderRadius: {
        lg: 'var(--radius)',
        md: 'calc(var(--radius) - 2px)',
        sm: 'calc(var(--radius) - 4px)',
        panel: 'var(--radius-panel)',
        big: 'var(--radius-big)',
      },
      colors: {
        /* No system palette: Tailwind's named hues resolve to the status tokens, so a stray green-600 or
         * red-50 still lands on the WorkAF ok / danger / gold / running colours (light and dark). */
        ...statusHue('green', 'status-success'),
        ...statusHue('emerald', 'status-success'),
        ...statusHue('red', 'status-error'),
        ...statusHue('rose', 'status-error'),
        ...statusHue('amber', 'status-warning'),
        ...statusHue('yellow', 'status-warning'),
        ...statusHue('orange', 'status-warning'),
        ...statusHue('blue', 'status-info'),
        ...statusHue('sky', 'status-info'),
        background: 'hsl(var(--background))',
        foreground: 'hsl(var(--foreground))',
        card: {
          DEFAULT: 'hsl(var(--card))',
          foreground: 'hsl(var(--card-foreground))',
        },
        popover: {
          DEFAULT: 'hsl(var(--popover))',
          foreground: 'hsl(var(--popover-foreground))',
        },
        primary: {
          DEFAULT: 'hsl(var(--primary))',
          foreground: 'hsl(var(--primary-foreground))',
        },
        secondary: {
          DEFAULT: 'hsl(var(--secondary))',
          foreground: 'hsl(var(--secondary-foreground))',
        },
        muted: {
          DEFAULT: 'hsl(var(--muted))',
          foreground: 'hsl(var(--muted-foreground))',
        },
        accent: {
          DEFAULT: 'hsl(var(--accent))',
          foreground: 'hsl(var(--accent-foreground))',
        },
        destructive: {
          DEFAULT: 'hsl(var(--destructive))',
          foreground: 'hsl(var(--destructive-foreground))',
        },
        border: 'hsl(var(--border))',
        input: 'hsl(var(--input))',
        ring: 'hsl(var(--ring))',
        chart: {
          1: 'hsl(var(--chart-1))',
          2: 'hsl(var(--chart-2))',
          3: 'hsl(var(--chart-3))',
          4: 'hsl(var(--chart-4))',
          5: 'hsl(var(--chart-5))',
          6: 'hsl(var(--chart-6))',
        },
        sidebar: {
          DEFAULT: 'hsl(var(--sidebar-background))',
          foreground: 'hsl(var(--sidebar-foreground))',
          primary: 'hsl(var(--sidebar-primary))',
          'primary-foreground': 'hsl(var(--sidebar-primary-foreground))',
          logo: 'hsl(var(--sidebar-logo))',
          'logo-foreground': 'hsl(var(--sidebar-logo-foreground))',
          accent: 'hsl(var(--sidebar-accent))',
          'accent-foreground': 'hsl(var(--sidebar-accent-foreground))',
          border: 'hsl(var(--sidebar-border))',
          ring: 'hsl(var(--sidebar-ring))',
        },
        // Domain-specific status colors
        'status-success': 'hsl(var(--status-success))',
        'status-warning': 'hsl(var(--status-warning))',
        'status-error': 'hsl(var(--status-error))',
        'status-info': 'hsl(var(--status-info))',
        'status-neutral': 'hsl(var(--status-neutral))',
        'status-success-fill': 'hsl(var(--status-success-fill))',
        'status-warning-fill': 'hsl(var(--status-warning-fill))',
        'status-error-fill': 'hsl(var(--status-error-fill))',
        'status-info-fill': 'hsl(var(--status-info-fill))',
        'status-neutral-fill': 'hsl(var(--status-neutral-fill))',
        /** Surface layers: the page ground, a raised panel, and a sunken well. */
        ground: 'hsl(var(--ground))',
        panel: 'hsl(var(--panel))',
        well: 'hsl(var(--well))',
        rule: 'hsl(var(--rule))',
        /** WorkAF language roles: a field tint, the pressed fill, the strong line, the second ink, the faint ink
         *  (placeholders only), the tooltip pill, needs-you gold, and connection health. */
        field: 'hsl(var(--field))',
        press: 'hsl(var(--press))',
        'line-strong': 'hsl(var(--line-strong))',
        'ink-2': 'hsl(var(--ink-2))',
        faint: 'hsl(var(--faint))',
        tip: { DEFAULT: 'hsl(var(--tip))', foreground: 'hsl(var(--tip-foreground))' },
        gold: { DEFAULT: 'hsl(var(--gold))', ink: 'hsl(var(--gold-ink))' },
        ok: 'hsl(var(--ok))',
        /** Agent identity lines in the run tree: the WorkAF categorical order, never cycled; 6 is "others". */
        line: {
          1: 'hsl(var(--line-1))', 2: 'hsl(var(--line-2))', 3: 'hsl(var(--line-3))',
          4: 'hsl(var(--line-4))', 5: 'hsl(var(--line-5))', 6: 'hsl(var(--line-6))',
        },
      },
      transitionTimingFunction: { lang: 'var(--ease)' },
      // One key: a second transitionDuration here once replaced this one and dropped duration-fast, -fill and -enter.
      transitionDuration: { fast: 'var(--dur-fast)', fill: 'var(--dur-fill)', enter: 'var(--dur-enter)' },
      keyframes: {
        'accordion-down': {
          from: { height: '0' },
          to: { height: 'var(--radix-accordion-content-height)' },
        },
        'accordion-up': {
          from: { height: 'var(--radix-accordion-content-height)' },
          to: { height: '0' },
        },
      },
      animation: {
        'accordion-down': 'accordion-down 0.2s ease-out',
        'accordion-up': 'accordion-up 0.2s ease-out',
      },
    },
  },
  plugins: [require("tailwindcss-animate")],
}
