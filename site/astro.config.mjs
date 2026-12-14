// Bonsai AI Engine's GitHub Pages site (https://shibukawa.github.io/bonsaiai/).
// English is the root locale; Japanese pages go under src/content/docs/ja/ with the same file names.
// A page without its Japanese version shows the English one with a notice.
import { defineConfig } from "astro/config";
import starlight from "@astrojs/starlight";

export default defineConfig({
  site: "https://shibukawa.github.io",
  base: "/bonsaiai",
  integrations: [
    starlight({
      title: "Bonsai AI Engine",
      description: "Small AI on the NPU you already have.",
      logo: { src: "./src/logo.png" },
      favicon: "/favicon.png",
      defaultLocale: "root",
      locales: {
        root: { label: "English", lang: "en" },
        ja: { label: "日本語", lang: "ja" },
      },
      social: [{ icon: "github", label: "GitHub", href: "https://github.com/shibukawa/bonsaiai" }],
      editLink: { baseUrl: "https://github.com/shibukawa/bonsaiai/edit/main/site/" },
      customCss: ["./src/styles/custom.css"],
      components: { Hero: "./src/components/Hero.astro" },
      // For all users first, then three audiences. Tools, Library, Samples and ai-dev are folders: a page added there shows up in
      // its group by itself (its place by frontmatter sidebar.order; the folder's index is order 0).
      sidebar: [
        {
          label: "For all users",
          translations: { ja: "すべての人へ" },
          items: [
            { autogenerate: { directory: "architecture" } },
            { label: "Models", translations: { ja: "モデル" }, slug: "models" },
            { label: "Performance", translations: { ja: "性能の参考値" }, slug: "performance" },
          ],
        },
        {
          label: "For users",
          translations: { ja: "使う人へ" },
          items: [
            { label: "Install", translations: { ja: "インストール" }, slug: "install" },
            { label: "Tools", translations: { ja: "ツール" }, items: [{ autogenerate: { directory: "tools" } }] },
            { label: "NPUs and limits", translations: { ja: "NPU ごとの注意" }, slug: "npus" },
          ],
        },
        {
          label: "For app developers",
          translations: { ja: "アプリの開発者へ" },
          items: [
            { label: "Library", translations: { ja: "ライブラリ" }, items: [{ autogenerate: { directory: "library" } }] },
            { label: "Samples", translations: { ja: "サンプル" }, items: [{ autogenerate: { directory: "samples" } }] },
          ],
        },
        {
          label: "For AI developers",
          translations: { ja: "AI の開発者へ" },
          items: [
            { autogenerate: { directory: "ai-dev" } },
            { label: "Weight formats by NPU", translations: { ja: "NPU ごとの重みの形式" }, slug: "npus" },
          ],
        },
      ],
    }),
  ],
});
