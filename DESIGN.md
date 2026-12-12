---
name: Math-driven projects
description: A clean dark index and shared workbench base for 28 project pages.
colors:
  bg: "#0d1117"
  panel: "#151b23"
  raised: "#1c232d"
  line: "#262e39"
  line-strong: "#353f4c"
  text: "#e6edf3"
  muted: "#8b96a3"
  faint: "#808b99"
  link-blue: "#6ca4f8"
  link-blue-strong: "#8db9fa"
  blue-ink: "#061a38"
  row-hover: "#1c232d"
  focus-blue: "#6ca4f8"
typography:
  title:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, sans-serif"
    fontSize: "17px"
    fontWeight: 600
    letterSpacing: "-0.01em"
  body:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.45
  pane-heading:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, sans-serif"
    fontSize: "13px"
    fontWeight: 600
  tile-label:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, sans-serif"
    fontSize: "12px"
    fontWeight: 500
rounded:
  control: "6px"
  key: "3px"
spacing:
  pane-x: "16px"
  pane-y: "14px"
  tile-gap: "6px"
components:
  button-primary:
    backgroundColor: "{colors.link-blue}"
    textColor: "{colors.blue-ink}"
    rounded: "{rounded.control}"
    padding: "9px 18px"
  button-primary-running:
    backgroundColor: "{colors.raised}"
    textColor: "{colors.text}"
  button-quiet:
    backgroundColor: "{colors.raised}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    padding: "6px 12px"
  project-row:
    backgroundColor: "{colors.panel}"
    textColor: "{colors.text}"
    padding: "9px 14px"
  project-row-hover:
    backgroundColor: "{colors.row-hover}"
    textColor: "{colors.link-blue-strong}"
---

# Design System: Math-driven projects

## Overview
**Creative North Star: "The Instrument Bench"**

The hub is a dense, filterable index: a sticky top bar with the title and a filter field, one line on what the collection is, then three grouped tables (the mathematics, practical tools, two more) of number, project and mathematics, where each whole row opens its demo. It replaced a light editorial list with Google fonts and fixed that list's duplicated rows for 19–28. `shared/workbench.css` carries the same tokens and components (top bar, buttons, segmented control, switch, key caps) for the project pages, which move onto it in batches. The treatment is shared with Caden's other project front ends; the craft bar is Observable and Chrome DevTools.

**Key Characteristics:**
- An index is a table, not a gallery of cards.
- Find by name or by mathematics: the filter matches every word typed, and / focuses it.
- One shared base; a page may override the accent for its subject.

## Colors
Neutral blue-greys with one blue for links and focus.

### Primary
- **Link Blue** (#6ca4f8): focus rings; the hovered project title in #8db9fa. A project page may set its own accent.

### Neutral
- **Stage Black** (#0d1117), **Panel** (#151b23), **Raised** (#1c232d): ground, table body, header row and row hover.
- **Hairline** (#262e39), **Strong Hairline** (#353f4c).
- **Text** (#e6edf3), **Muted** (#8b96a3), **Faint** (#808b99).

### Named Rules
**The Quiet Index Rule.** The hub uses no saturated colour except link blue on hover and focus; the projects' own pages carry their colour.

## Typography
**UI font:** the system stack throughout; tabular figures for project numbers.

### Hierarchy
- **Title** (600, 17px).
- **Group heading** (600, 15px) with a Muted 13px description on the same line.
- **Row** (500, 14px) project name; Muted 14px mathematics.
- **Column heading** (500, 12px, Muted) on Raised.

## Layout
Sticky top bar, then a 1080px column. Tables fill the column: number 4.5rem, mathematics 38%. Under 720px the header row hides and each row becomes number beside name over mathematics.

## Elevation & Depth
Flat. Tables are a hairline box with 6px radius; no shadows.

## Shapes
6px radius on tables, inputs and buttons.

## Components
- **Project row:** the whole row is the link (a stretched ::after); hover raises the row and tints the title; keyboard focus outlines the row.
- **Filter:** search input with a live count ("28 projects", "3 of 28"); groups with no matches hide; an empty message offers a broader word.
- **Credit line:** Faint 12px under the tables. Keep it: Caden asked for the Claude front-end credit to stay on this hub.

## Project pages
Each project page keeps its own layout and its subject's accent colours (01 blue/amber for forward/backward, 02 polariscope violet, 03 pink/blue, 04 Cornell-box red/green with amber, 05 copper), on the shared dark neutrals and system type. `shared/page.css` loads last on every converted page and sets the frame: body type, 28px titles with no per-letter animation, 20px section heads, the "← All 28 projects" back link, focus and selection. Selected chips use a raised grey with the page's accent as the border; no control is filled with the text colour.

All 28 pages are converted (batches 1–6). 12 draws its QR label and photo dark-on-white on purpose, like a printed label. Static result figures (matplotlib PNGs) still have white grounds.

## Do's and Don'ts
### Do:
- **Do** keep every project one click from the hub.
- **Do** keep project numbers, since the folders and back links use them.
- **Do** build project pages on shared/workbench.css.

### Don't:
- **Don't** turn the index into cards or tiles.
- **Don't** remove the credit line.
