# Design System Document: Clinical Precision & Tonal Depth

## 1. Overview & Creative North Star
**Creative North Star: "The Ethereal Laboratory"**

In the high-stakes environment of medical AI, "standard" UI often feels cluttered and anxiety-inducing. This design system departs from the traditional "boxed-in" medical software look. Instead, it adopts a high-end editorial approach where data is treated with the reverence of a scientific journal and the fluidity of modern digital craftsmanship. 

By leveraging **Tonal Layering** over rigid containment, we create a "breathe-easy" atmosphere. We move away from the "industrial" feel of heavy borders and gray lines, moving toward an interface that feels like it’s composed of light and depth. The goal is to reduce cognitive load for healthcare workers by emphasizing intentional asymmetry and a hierarchy driven by soft color shifts rather than structural noise.

---

## 2. Colors & Surface Philosophy
The palette is grounded in professional blues and sterile neutrals, but its application is anything but clinical.

### The "No-Line" Rule
To achieve a premium, seamless feel, **1px solid borders are strictly prohibited for sectioning.** Boundaries between different functional areas must be defined solely through background color shifts. 
*   *Implementation:* A dashboard sidebar might use `surface-container-low`, while the main workspace sits on `surface`. This creates a natural, intuitive boundary without "cutting" the user’s vision with lines.

### Surface Hierarchy & Nesting
Treat the UI as a series of stacked, fine paper sheets. Use the `surface-container` tiers to define "importance" through depth:
*   **Background / Main Workspace:** `surface` (#f8f9fa)
*   **Primary Content Containers:** `surface-container-lowest` (#ffffff) – This provides a "pop" against the background.
*   **Secondary Utility Panels:** `surface-container` (#edeeef)
*   **Nested Metadata/Search Bars:** `surface-container-highest` (#e1e3e4)

### The "Glass & Gradient" Rule
For floating elements (modals, tooltips, or diagnostic overlays), use **Glassmorphism**. Apply `surface` with a 70-80% opacity and a `backdrop-blur` (12px-20px). This allows clinical data to feel integrated into the environment. 
*   **Signature Texture:** For primary CTAs or Hero status cards, utilize a subtle linear gradient from `primary` (#004a78) to `primary_container` (#00629e) at a 135-degree angle. This adds a "soul" to the data that flat color cannot provide.

---

## 3. Typography
We utilize **Inter** for its mathematical precision and high x-height, essential for legibility in diagnostic data.

*   **Display (Large/Medium):** Reserved for high-level diagnostic outcomes or critical patient counts. Use `display-md` (2.75rem) to create an editorial "anchor" on the page.
*   **Headline & Title:** Used for patient names and section headers. Combine `headline-sm` (1.5rem) with generous letter spacing (-0.02em) for a modern, authoritative feel.
*   **Body & Labels:** All medical data points use `body-md` (0.875rem) or `label-md` (0.75rem). 
*   **Hierarchy Note:** High contrast in scale (e.g., placing a `label-sm` directly above a `display-sm`) is encouraged to create a sophisticated, asymmetrical layout that guides the eye to critical numbers first.

---

## 4. Elevation & Depth
In this system, "Elevation" is a feeling, not a shadow.

*   **The Layering Principle:** Depth is achieved by "stacking." A `surface-container-lowest` card placed on a `surface-container-low` section creates a soft, natural lift.
*   **Ambient Shadows:** For elements that truly float (e.g., a critical diagnostic alert), use "Ambient Shadows." Shadows must be extra-diffused. 
    *   *Spec:* `offset-y: 8px, blur: 24px, color: rgba(25, 28, 29, 0.06)`. 
    *   Never use pure black; always tint the shadow with the `on-surface` color.
*   **The "Ghost Border" Fallback:** If accessibility requirements demand a border (e.g., in high-contrast modes), use a "Ghost Border." Apply `outline-variant` (#c0c7d1) at **15% opacity**. It should be felt, not seen.

---

## 5. Components

### Buttons
*   **Primary:** Gradient of `primary` to `primary_container`. `xl` roundedness (0.75rem).
*   **Secondary:** `secondary_container` background with `on_secondary_container` text. No border.
*   **Tertiary:** Ghost style. `on_surface_variant` text. Use `surface_container_high` on hover.

### Diagnostic Chips
*   Use `full` (9999px) roundedness.
*   **Success (Normal):** Background `surface_container_lowest`, text `primary`, with a small 4px dot of `primary`.
*   **Warning (Attention):** Background `tertiary_container`, text `on_tertiary_fixed_variant`.

### Input Fields
*   Background: `surface_container_low`. 
*   Border: None, except for a 2px bottom-accent of `primary` only when focused.
*   Transitions: Ensure a soft fade-in of the background color on hover.

### Cards & Lists (The Divider-Free Rule)
*   **Strictly forbid divider lines.** 
*   Separate list items using `12px` of vertical white space.
*   For complex data tables, use alternating tonal shifts (Zebra striping) using `surface` and `surface-container-low` instead of horizontal rules.

### Diagnostic Overlays (Unique Component)
*   For AI-generated insights, use a glassmorphic panel with a `surface_tint` (#01629e) glow (opacity 5%) at the edges to signify "Active Intelligence."

---

## 6. Do’s and Don’ts

### Do:
*   **Do** use asymmetrical margins. A wider left-hand gutter for headlines creates a sophisticated editorial rhythm.
*   **Do** use `primary_fixed_dim` for icons to give them a softer, more integrated look than high-contrast primary blue.
*   **Do** prioritize white space as a functional tool to separate patient vitals.

### Don’t:
*   **Don't** use 100% opaque borders. They clutter the clinical environment and increase user fatigue.
*   **Don't** use standard "drop shadows" (e.g., 0px 2px 4px). They look dated and "cheap."
*   **Don't** cram data. If the information is dense, use a `surface-container-lowest` card to give it "breathing room" from the rest of the interface.