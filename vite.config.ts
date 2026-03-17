import { defineConfig } from 'vite'

const [owner, repoName] = (process.env.GITHUB_REPOSITORY ?? '/').split('/')
const githubPagesBase =
  repoName && owner
    ? repoName === `${owner}.github.io`
      ? '/'
      : `/${repoName}/`
    : '/'

const base = process.env.BASE_PATH ?? (process.env.GITHUB_ACTIONS === 'true' ? githubPagesBase : '/')

export default defineConfig({
  base,
})
