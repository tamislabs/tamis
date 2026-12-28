"""A small made-up help centre for a note-taking app, used by the examples. Not real data."""

QUESTION = "What is the refund window for annual plans?"

DOCS = [
    {"title": "Plans and pricing",
     "text": "Larkspur Notes has three plans. Free includes 3 notebooks and 100 MB of storage. Plus costs $6 a month "
             "or $60 a year and adds unlimited notebooks, 20 GB of storage and offline access. Team costs $12 per "
             "seat a month, billed annually only, and adds shared notebooks, admin controls and audit logs. Prices "
             "do not include sales tax, which is added at checkout where it applies."},
    {"title": "Refunds",
     "text": "Monthly plans can be cancelled at any time; you keep access until the end of the paid month and are not "
             "charged again, but partial months are not refunded. Annual plans can be refunded in full within 30 "
             "days of purchase or renewal. After 30 days, an annual plan can still be cancelled, and it stays active "
             "until the end of the paid year, but no refund is given. Refunds go back to the original payment method "
             "and usually arrive within 5 to 10 business days."},
    {"title": "Changing plans",
     "text": "You can upgrade at any time from Settings, then Billing. When you upgrade, the unused part of your current "
             "plan is credited against the new one. Downgrades take effect at the end of the current billing period. "
             "If your storage is above the new plan's limit, your notes stay readable, but you cannot add new files "
             "until you are under the limit."},
    {"title": "Exporting your data",
     "text": "You can export every notebook as Markdown, HTML or PDF from Settings, then Data. Exports include "
             "attachments and are prepared in the background; we email a download link when the export is ready. "
             "Links expire after 7 days. Team admins can export all shared notebooks at once."},
    {"title": "Deleting your account",
     "text": "Deleting your account removes your notes, attachments and sharing links. Deleted data is kept for 14 days "
             "in case you change your mind, then erased from our servers; backups are overwritten within 35 days. "
             "Deleting your account does not cancel an App Store or Google Play subscription, which you must cancel "
             "in the store."},
    {"title": "Support",
     "text": "Email support is available to everyone and usually answers within one business day. Plus and Team "
             "customers can also use live chat, Monday to Friday, 9:00 to 18:00 Central European Time. Team admins "
             "get a named contact for billing questions. We do not offer phone support."},
    {"title": "Security",
     "text": "Notes are encrypted in transit with TLS 1.3 and at rest with AES-256. Team plans support single sign-on "
             "with SAML and SCIM provisioning. We run an independent security audit once a year and publish a "
             "summary on our trust page. You can turn on two-factor authentication from Settings, then Security."},
    {"title": "Offline access",
     "text": "On Plus and Team plans, notebooks you mark as offline are stored on your device and stay editable without "
             "a connection. Changes sync when you are back online; if the same note was edited in two places, both "
             "versions are kept and the newer one is shown first."},
]
