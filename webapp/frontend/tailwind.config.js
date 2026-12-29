/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#FAF7F2',
        surface: '#FFFFFF',
        subtle: '#F3EDE3',
        hairline: '#E5DDD0',
        ink: '#1F2421',
        'ink-secondary': '#57605A',
        terracotta: '#C85A32',
        'terracotta-hover': '#A94825',
        forest: '#1F6F54',
        urgent: '#B83227',
        watch: '#C97A16',
        healthy: '#2D7A4D',
      },
      fontFamily: {
        serif: ['Fraunces', 'Georgia', 'Cambria', 'serif'],
        sans: ['"Plus Jakarta Sans"', 'Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      boxShadow: {
        editorial: '0 1px 2px rgba(31, 36, 33, 0.05), 0 6px 20px rgba(31, 36, 33, 0.04)',
      },
    },
  },
  plugins: [],
}
