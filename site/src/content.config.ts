import { defineCollection } from "astro:content";
import { z } from "astro/zod";
import { docsLoader } from "@astrojs/starlight/loaders";
import { docsSchema } from "@astrojs/starlight/schema";

export const collections = {
  docs: defineCollection({
    loader: docsLoader(),
    schema: docsSchema({
      extend: z.object({
        // The hero picture's caption, shown on hover (src/components/Hero.astro).
        heroCredit: z
          .object({ label: z.string(), model: z.string(), prompt: z.string(), note: z.string().optional() })
          .optional(),
      }),
    }),
  }),
};
