# raymogg.com

Personal site. Plain HTML and CSS, no build step, hosted on GitHub Pages.

## Structure

```
index.html                 Home: intro, experience, research
projects/index.html        Projects: tile grid
projects/covers/           16:10 cover images for the tiles
projects/<slug>/           Project write-ups (e.g. foragers-world)
writing/index.html         Writing: post list
writing/_template/         Starting point for a new post (not published)
cv/                        CV page + PDF
styles.css                 Shared stylesheet
tools/make_covers.py       Generates the project cover SVGs
```

Every page carries the same top nav (Home / Projects / Writing / CV). Links are
relative, so pages one folder deep use `../` and two deep use `../../`.

## Adding a post

1. `cp -r writing/_template writing/<slug>` and write the post in
   `writing/<slug>/index.html`. Images and post-specific CSS/JS go in the same folder.
2. Add an `<li>` to the top of the list in `writing/index.html` (the format is in the
   comment there). The "nothing here yet" message hides itself once a post is listed.

`_template` starts with an underscore, so GitHub Pages (Jekyll) does not publish it.

## Adding a project

1. Add a cover: write a function in `tools/make_covers.py`, register it in `COVERS`, and
   run `python3 tools/make_covers.py`. Or drop any 16:10 image into `projects/covers/`.
2. Copy a `<li class="tile">` in `projects/index.html` (newest first).
3. For an on-site write-up, add `projects/<slug>/index.html` with the nav's Projects
   link marked `aria-current="true"`.

## Local preview

```
python3 -m http.server 8000
```
