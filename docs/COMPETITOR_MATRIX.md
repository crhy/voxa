# Voxa vs Siri / Alexa+ / Gemini Live / ChatGPT Voice

Checked capability matrix: what the big assistants ship, and which exact Voxa tool (or no tool at all) covers
each row. Every "Voxa tool" cell is a tool name registered in `voxa/agent/registry.py` via
`voxa/agent/tools/` (see the full list below) or `missing`. For every `missing` row the last column gives an
open crhy/voxa issue (`#<n>`) or a `seed:` one-line task idea sized for a 1-2 hour Strata task.

Competitor facts checked against public knowledge as of 2026-12-01 (Claude brief): Alexa+ leads on shipped
agentic actions (bookings, smart home); Gemini Live leads on conversation/factual answers and is going agentic
(web tasks); Siri (iOS 27) is rebuilt on Gemini with beta features personal context, on-screen awareness and
in-app actions. Local voice loops report ~0.5-1.0 s end-of-speech to first word (PredGen arXiv 2506.15556,
RelayS2S arXiv 2603.23346).

## Tool list: Voxa's real tools (step 1)

261 tools registered by `voxa.agent.tools.default_registry()` (`ToolRegistry.names()`):

```
active_window_name
backup_last
backup_now
battery_level
bills_due
bills_remind
bitcoin_balance
bitcoin_buy
bitcoin_orders
bitcoin_price
browse
budget_set
budget_status
calculate
calendar_add
calendar_add_weekly
calendar_busy
calendar_cancel
calendar_conflicts
calendar_day
calendar_free
calendar_move
calendar_next
calendar_week
cancel_reminders
change_character
change_theme
check_system_version
cleanup_text
click_on
close_app
close_window
close_yourself
compare_prices
compiz_control
compose_gmail
conversation_summary
convert_file
copy_file
cpu_status
daily_briefing
date_forget
date_remember
date_upcoming
date_when
deal_results
delete_last_note
directions
disk_space
doc_extract
download_file
download_iso
empty_trash
event_plan
exchange_rate
expense_add
expense_breakdown
expense_spreadsheet
expense_total
expense_undo
fact_check
family_add
family_remove
family_week
file_dialog
fill_and_submit
fill_field
finance_count
finance_sort
finance_undo
find_deal
find_file
find_large_files
find_nearby
flight_status
focus_start
focus_status
focus_stop
forget_contact_email
forget_fact
forget_home_address
forget_name
forget_phone_number
form_fill
form_read
form_submit
get_contact_email
get_home_address
get_name
get_noise_cancellation
get_phone_number
go_back
gpu_choose
gpu_status
grocery_order
heads_up
hidden_files
home_colour
home_cover
home_devices
home_lock
home_scene
home_set
home_status
home_toggle
home_turn
hotel_options
image_search
import_statement
install_app
interpreter_start
interpreter_status
interpreter_stop
interpreter_switch
invoice_read
list_add
list_buttons
list_characters
list_clear
list_done
list_facts
list_folder
list_next
list_open_windows
list_pending
list_progress
list_radio
list_read
list_reminders
list_remove
list_tv
local_events
local_news
local_weather
lock_screen
look_up
mail_read
mail_summary
make_folder
make_invoice
market
maximize_app
maximize_self
meal_idea
meal_plan
meal_shop
media_control
meeting_brief
meeting_note_actions
meeting_note_from_recording
meeting_note_recall
memory_free
minimize_all
minimize_app
minimize_self
model_status
move_file
now_playing
open_app
open_file
open_folder
open_notes
open_site
open_url
order_status
orders_arriving
page_outline
play_latest
play_music
play_on_app
play_radio
play_tv
play_video
play_youtube
presentation_make
press_button
press_key
product_results
project_status
project_steps
radio_genre
read_clipboard_aloud
read_notes
read_page
read_selection
read_text_file
read_window
recall_fact
receipt_log
recite_poem
remember_fact
rename_file
repeat_last
reservation_fill
reservation_plan
restore_all
restore_app
resume_app
ride_quote
say_in_language
say_text
scroll
search_file_contents
search_site
search_web
search_youtube
send_gmail
set_contact_email
set_github_owner
set_home_address
set_location
set_name
set_noise_cancellation
set_phone_number
set_reminder
set_timer
set_youtube_channel
show_picture
sort_folder_preview
statement_compare
statement_report
subscriptions_list
suggest_next_action
summarize_selection
switch_to
system_health
system_problems
system_volume
take_note
take_picture
take_screenshot
tell_date
tell_time
time_difference
top_cpu
top_memory
track_order
track_package
transcribe_file
trash_file
travel_doc_add
travel_doc_forget
travel_doc_list
travel_doc_when
travel_options
trip_cost
trip_forget
trip_plan
trip_read
turn_log_clear
turn_log_show
type_text
undo_file_action
uninstall_app
update_system
voxa_help
wait_for
web_search
what_did_i_forget
where_am_i
world_time
```

## The matrix

| capability | Siri | Alexa+ | Gemini | ChatGPT | Voxa tool | issue/seed |
|---|---|---|---|---|---|---|
| voice loop speed (end-of-speech to first word) | ~0.5 s on-device | ~0.5-1 s | ~0.5-1 s | ~0.5 s but paywalled voice modes | missing | #69 |
| wake word | "Siri" only | "Alexa" + custom names | "Hey Google" | push-to-talk, no wake word | missing | #136 |
| barge-in ("stop talking") | yes | yes | yes | yes | built-in: voxa/bargein.py | works today (docs/CAPABILITIES.md: barge-in ✅) |
| full-duplex (listens while speaking) | no | no | yes | no | missing | #106 |
| hears over own speakers (echo cancel) | yes | yes | yes | yes with headphones | missing | #72 |
| follow-up turn without wake word | yes | yes | yes | whole session | built-in: voxa/conversation.py | works today (follow-up window, docs/CAPABILITIES.md) |
| timers | yes | yes | yes | no | set_timer | - |
| alarms | yes | yes | yes | no | missing | #55 |
| reminders by voice | yes | yes | yes | no | set_reminder | - |
| reminder list | yes | yes | yes | no | list_reminders | - |
| reminder cancel | yes | yes | yes | no | cancel_reminders | - |
| calendar add event | yes | yes | yes | no | calendar_add | - |
| calendar what is next | yes | yes | yes | no | calendar_next | - |
| calendar conflict check | yes | yes | partial | no | calendar_conflicts | - |
| email compose | via Mail | no | Gmail | in-app only | compose_gmail | - |
| email summary | partial | no | Gmail | with file upload | mail_summary | - |
| SMS / chat read and send (Signal, WhatsApp, Telegram) | iMessage only | no | RCS | no | missing | #58 |
| make and hold a phone call | no | no | yes | no | missing | #42 |
| make appointments by phone | no | Alexa calling, no booking | no | no | missing | #59 |
| local music playback | no | no | no | no | play_music | - |
| streaming music service (Spotify, Amazon Music) | Apple Music | yes | YouTube Music | no | missing | seed: 1h: play_on_app case that launches the Spotify desktop player and queues a playlist |
| live radio | no | yes | yes | no | play_radio | - |
| local TV / live TV | no | no | no | no | play_tv | - |
| YouTube | partial via web | no | yes | no | play_youtube | - |
| media transport (play/pause/next) | yes | yes | yes | no | media_control | - |
| smart home device on/off | HomeKit | yes, built-in hubs | yes | no | home_turn | - |
| smart home scenes | yes | yes | yes | no | home_scene | - |
| smart home ecosystem breadth (many vendors) | HomeKit vendors | huge skill/device catalog | Google Home devices | no | missing | seed: 1h: home_status test + doc that enumerates every supported device kind and protocol |
| shopping list | yes | yes | no | no | list_add | - |
| grocery order | no | yes | partial | no | grocery_order | - |
| track existing orders | no | yes | no | no | track_order | - |
| buy things online (checkout) | no | yes, Dash/replace | no | no | missing | #51 |
| compare prices | no | no | shopping results | no | compare_prices | - |
| find deals | no | no | no | no | find_deal | - |
| order a ride | no | no | Maps link | no | ride_quote | - |
| search and buy airline tickets | no | no | agentic web tasks | no | missing | #48 |
| find and book hotel rooms | no | no | agentic web tasks | no | missing | #49 |
| flight status | yes | no | yes | no | flight_status | - |
| trip planning | no | no | partial | no | trip_plan | - |
| directions | yes | partial | yes | no | directions | - |
| find nearby places | yes | no | yes | no | find_nearby | - |
| book a restaurant table | no | no | agentic web tasks | no | reservation_plan | - |
| local news | partial | yes | yes | yes, web search | local_news | - |
| local weather | yes | yes | yes | yes | local_weather | - |
| daily briefing | yes | Flash Briefings | yes | no | daily_briefing | - |
| web answers with sources | web results | yes | yes, grounding | yes, browsing | search_web | - |
| fact check a claim | no | no | partial | partial | fact_check | - |
| read a page aloud | no | no | yes, screen share | no | read_page | - |
| screen awareness (what is on screen) | beta, iOS 27 | no | yes, screen grounding | no, upload only | missing | #17 |
| in-app actions (App Intents style) | beta, iOS 27 | no | no | no | click_on | - |
| app control (buttons, keys, scrolling) | no | no | no | no | press_button | - |
| screenshot | yes | n/a | no | no | take_screenshot | - |
| personal memory (facts about you) | beta, personal context | no | no | yes, memory | remember_fact | - |
| personal profile (name, contacts) | yes | no | yes | no | set_name | - |
| routines and scheduled tasks | Shortcuts | yes, routines | partial | no | missing | #67 |
| live translation / interpreter mode | yes | yes | yes | yes, voice | say_in_language | - |
| dictation into any app | yes | no | yes, Gboard | no | type_text | - |
| fill in forms and documents | no | no | partial | no | form_fill | - |
| documents: read and extract | no | no | yes, Gemini Lens | yes, files | doc_extract | - |
| make and send invoices | no | no | no | no | make_invoice | - |
| bank statements: import, summarise, compare | no | no | no | no | import_statement | - |
| find and organise files | no | no | Drive only | yes, files | find_file | - |
| expenses and budget | no | no | no | no | expense_add | - |
| offline and private (no cloud required) | partial on Apple silicon | no | no | no | built-in: voxa/llamacpp.py | works today: Whisper, Spaced 0.8b and the face run locally; web lookups are the only network use |
| cost | free, on-device | free device + Echo sub | Gemini sub tiers | ChatGPT Plus for voice | built-in: LICENSE | free and open source; no subscription |
| conversation summary | no | no | no | yes | conversation_summary | - |

## How to read the gap rows

- `missing` + `#<n>`: crhy/voxa already tracks this; the linked issue is the seed.
- `built-in: <path>`: works today in Voxa's own pipeline (not a registered tool); the path names the module.
- `missing` + `seed:`: no issue yet; the seed is written to fit one 1-2 hour Strata task.
- Open issues referenced above (checked 2026-12-02 with `gh issue list -R crhy/voxa --state open`):
  #69, #136, #106, #72, #55, #58, #42, #59, #51, #48, #49, #17, #67.
- The checker for this file is `tools/check_matrix.py`: it re-derives the tool list from the live registry,
  so a tool renamed or removed in code fails the gate here.
